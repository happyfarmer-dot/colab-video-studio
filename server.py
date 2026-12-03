import io
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image
from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

try:
    from deep_translator import GoogleTranslator
except Exception:
    GoogleTranslator = None

app = FastAPI(title="Colab Video Studio v3 Backend (Subprocess Isolated)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

START_TIME = time.time()
ACCESS_TOKEN = os.environ.get("CVS_ACCESS_TOKEN", "").strip()
DRIVE_BACKUP_DIR = os.environ.get("CVS_DRIVE_DIR", "").strip()
SHUTDOWN_SENTINEL = Path(os.environ.get("CVS_SHUTDOWN_SENTINEL", "/tmp/cvs_shutdown_request"))

BASE_DIR = Path(__file__).resolve().parent
STAGE1_SCRIPT = os.environ.get("CVS_STAGE1_SCRIPT", str(BASE_DIR / "worker_stage1.py"))
STAGE2_SCRIPT = os.environ.get("CVS_STAGE2_SCRIPT", str(BASE_DIR / "worker_stage2.py"))

OUTPUT_DIR = Path(os.environ.get("CVS_OUTPUT_DIR", "/tmp/cvs_outputs"))
UPLOAD_DIR = Path(os.environ.get("CVS_UPLOAD_DIR", "/tmp/cvs_uploads"))
WORK_DIR = Path(os.environ.get("CVS_WORK_DIR", "/tmp/cvs_work"))
for _d in (OUTPUT_DIR, UPLOAD_DIR, WORK_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def query_gpu_nvidia_smi() -> dict:
    """Query GPU via nvidia-smi without importing torch (keeps server RAM < 80MB)."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        if not out:
            raise RuntimeError("empty")
        first_line = out.splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        name = parts[0]
        total_gb = round(float(parts[1]) / 1024.0, 1)
        used_gb = round(float(parts[2]) / 1024.0, 1)
        if total_gb >= 36:
            tier, label = "high", "A100/高階 BF16 滿血"
        elif total_gb >= 20:
            tier, label = "mid", "L4/24GB 加速最佳化"
        else:
            tier, label = "t4", "T4/15GB 子程序隔離防斷線"
        return {
            "gpu_name": name,
            "vram_total_gb": total_gb,
            "vram_used_gb": used_gb,
            "gpu_tier": tier,
            "precision_label": label,
        }
    except Exception:
        return {
            "gpu_name": "CPU (未偵測到 GPU)",
            "vram_total_gb": 0.0,
            "vram_used_gb": 0.0,
            "gpu_tier": "t4",
            "precision_label": "子程序隔離模式",
        }


# State
jobs_lock = threading.Lock()
jobs_map: Dict[str, dict] = {}
jobs_order: List[str] = []
job_queue: "queue.Queue[str]" = queue.Queue()
worker_busy = False
active_model_label: Optional[str] = None


def verify_token(x_access_token: Optional[str], query_token: Optional[str] = None):
    if not ACCESS_TOKEN:
        return
    provided = x_access_token or query_token
    if provided != ACCESS_TOKEN:
        raise HTTPException(status_code=401, detail="Unauthorized")


def has_non_ascii(text: str) -> bool:
    return any(ord(ch) > 127 for ch in text)


def translate_to_english(text: str) -> str:
    if GoogleTranslator is not None:
        try:
            res = GoogleTranslator(source="auto", target="en").translate(text)
            if res and res.strip() and not has_non_ascii(res):
                return res.strip()
        except Exception:
            pass
    try:
        url = (
            "https://translate.googleapis.com/translate_a/single"
            "?client=gtx&sl=auto&tl=en&dt=t&q=" + urllib.parse.quote(text)
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            translated = "".join(part[0] for part in data[0] if part and part[0])
            if translated.strip():
                return translated.strip()
    except Exception:
        pass
    return text


def translate_and_enhance(prompt: str, auto_enhance: bool) -> str:
    base = prompt.strip()
    translated = translate_to_english(base) if (auto_enhance and has_non_ascii(base)) else base
    if not auto_enhance:
        return translated
    # Expand short prompts into rich cinematic director descriptions (critical for Wan 2.1 & LTX quality)
    if len(translated.split()) < 22:
        return (
            f"A cinematic, photorealistic live-action film shot of {translated}. "
            "Medium wide establishing shot with smooth steady camera movement, "
            "rich natural textures, realistic physics and lighting, volumetric depth, "
            "cinematic color grading, shallow depth of field, ultra detailed, 4k film grain."
        )
    return (
        f"{translated}. Photorealistic cinematic lighting, smooth natural motion, "
        "rich textures, sharp focus, high quality film look."
    )


def update_job(job_id: str, **kwargs):
    with jobs_lock:
        if job_id in jobs_map:
            jobs_map[job_id].update(kwargs)


def run_isolated_stage(cmd: List[str], job_id: str, stage_name: str):
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail_lines: List[str] = []
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("PROGRESS:"):
            try:
                payload = json.loads(line[len("PROGRESS:"):])
                update_job(
                    job_id,
                    progress=int(payload.get("progress", 0)),
                    message=str(payload.get("message", "")),
                )
            except Exception:
                pass
        else:
            tail_lines.append(line)
            if len(tail_lines) > 30:
                tail_lines.pop(0)

    rc = proc.wait()
    if rc == 0:
        return

    joined = "\n".join(tail_lines)
    if rc == -9 or rc == 137:
        raise RuntimeError(
            f"{stage_name}因系統記憶體 (RAM) 不足中止 (SIGKILL -9)，後端仍保持連線。"
            "建議在 Colab 點「執行階段 → 變更執行階段類型」開啟「高 RAM」或切換至 L4 GPU。"
        )
    if "CUDA out of memory" in joined or "OutOfMemoryError" in joined:
        raise RuntimeError(
            f"{stage_name}時 GPU 記憶體 (VRAM) 不足。"
            "建議改選「⚡ 快速出片 (LTX-Video)」或在 Colab 切換至 L4 / A100 GPU。"
        )
    short_err = tail_lines[-1] if tail_lines else f"Exit code {rc}"
    raise RuntimeError(f"{stage_name}失敗 ({rc})：{short_err}")


def process_job(job_id: str):
    global worker_busy, active_model_label
    with jobs_lock:
        job = jobs_map.get(job_id)
        if not job or job["state"] == "cancelled":
            return
        job["state"] = "running"
        job["started_at"] = time.time()
        job["progress"] = 2
        job["message"] = "正在翻譯與最佳化提示詞..."

    worker_busy = True
    embeds_path = WORK_DIR / f"{job_id}_embeds.pt"
    try:
        enhanced = translate_and_enhance(job["prompt"], job["auto_enhance"])
        update_job(job_id, enhanced_prompt=enhanced, progress=4)

        quality = job["quality"]
        mode = job["mode"]
        aspect = job["aspect_ratio"]
        gpu_info = query_gpu_nvidia_smi()
        tier = gpu_info["gpu_tier"]
        dtype_flag = "fp16" if tier == "t4" else "bf16"

        active_model_label = (
            "Wan 2.1 1.3B (T2V)" if mode == "t2v" else "LTX-Video (I2V)"
        )
        neg_prompt = "worst quality, inconsistent motion, blurry, jittery, distorted"

        ts = time.strftime("%Y%m%d_%H%M%S")
        filename = f"cvs_{quality}_{mode}_{ts}_{job_id[:6]}.mp4"
        out_path = OUTPUT_DIR / filename

        if mode == "i2v":
            # Stage 1: Isolated 4-bit T5 encoding subprocess for LTX-Video I2V
            run_isolated_stage(
                [
                    sys.executable,
                    STAGE1_SCRIPT,
                    "--model-id", "Lightricks/LTX-Video",
                    "--prompt", enhanced,
                    "--negative-prompt", neg_prompt,
                    "--dtype", dtype_flag,
                    "--out", str(embeds_path),
                ],
                job_id,
                "文字編碼階段",
            )

        # Stage 2: Isolated video generation subprocess (Wan 2.1 for T2V, LTX-Video for I2V)
        stage2_cmd = [
            sys.executable,
            STAGE2_SCRIPT,
            "--quality", quality,
            "--mode", mode,
            "--aspect-ratio", aspect,
            "--tier", tier,
            "--prompt", enhanced,
            "--out", str(out_path),
        ]
        if mode == "i2v":
            stage2_cmd.extend(["--embeds", str(embeds_path)])
            if job.get("image_path"):
                stage2_cmd.extend(["--image", job["image_path"]])

        run_isolated_stage(stage2_cmd, job_id, "影片生成階段")

        if not out_path.exists():
            raise RuntimeError("影片輸出檔案不存在，請重試。")

        drive_backed_up = False
        if DRIVE_BACKUP_DIR and os.path.isdir(DRIVE_BACKUP_DIR):
            try:
                shutil.copy2(str(out_path), os.path.join(DRIVE_BACKUP_DIR, filename))
                drive_backed_up = True
            except Exception:
                drive_backed_up = False

        update_job(
            job_id,
            state="completed",
            progress=100,
            message="生成完成！",
            completed_at=time.time(),
            file_path=str(out_path),
            filename=filename,
            drive_backed_up=drive_backed_up,
        )
    except Exception as exc:
        update_job(
            job_id,
            state="failed",
            error=str(exc),
            message="生成失敗（後端仍保持連線）",
            completed_at=time.time(),
        )
    finally:
        worker_busy = False
        active_model_label = None
        if embeds_path.exists():
            try:
                embeds_path.unlink()
            except Exception:
                pass


def worker_loop():
    while True:
        job_id = job_queue.get()
        try:
            process_job(job_id)
        finally:
            job_queue.task_done()


threading.Thread(target=worker_loop, daemon=True).start()


def serialize_job(j: dict) -> dict:
    return {
        "id": j["id"],
        "mode": j["mode"],
        "quality": j["quality"],
        "aspect_ratio": j["aspect_ratio"],
        "prompt": j["prompt"],
        "enhanced_prompt": j.get("enhanced_prompt", ""),
        "state": j["state"],
        "progress": j["progress"],
        "message": j["message"],
        "error": j.get("error"),
        "created_at": j["created_at"],
        "started_at": j.get("started_at"),
        "completed_at": j.get("completed_at"),
        "filename": j.get("filename"),
        "drive_backed_up": j.get("drive_backed_up", False),
    }


class T2VJobRequest(BaseModel):
    prompt: str
    quality: str = "fast"
    aspect_ratio: str = "9:16"
    style_tags: List[str] = []
    auto_enhance: bool = True


@app.get("/api/health")
def health(x_access_token: Optional[str] = Header(default=None)):
    verify_token(x_access_token)
    gpu = query_gpu_nvidia_smi()
    return {
        "status": "ok",
        "gpu_name": gpu["gpu_name"],
        "gpu_tier": gpu["gpu_tier"],
        "precision_label": gpu["precision_label"],
        "vram_total_gb": gpu["vram_total_gb"],
        "vram_used_gb": gpu["vram_used_gb"],
        "uptime_sec": int(time.time() - START_TIME),
        "loaded_model": active_model_label or "子程序自動釋放（待命中）",
        "busy": worker_busy,
        "drive_backup": bool(DRIVE_BACKUP_DIR and os.path.isdir(DRIVE_BACKUP_DIR)),
    }


@app.get("/api/jobs")
def list_jobs(x_access_token: Optional[str] = Header(default=None)):
    verify_token(x_access_token)
    with jobs_lock:
        ordered = [serialize_job(jobs_map[jid]) for jid in reversed(jobs_order) if jid in jobs_map]
    return {"jobs": ordered}


@app.post("/api/jobs/t2v")
def enqueue_t2v(req: T2VJobRequest, x_access_token: Optional[str] = Header(default=None)):
    verify_token(x_access_token)
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="提示詞不可為空")
    job_id = uuid.uuid4().hex[:12]
    job = {
        "id": job_id,
        "mode": "t2v",
        "quality": "quality" if req.quality == "quality" else "fast",
        "aspect_ratio": req.aspect_ratio if req.aspect_ratio in ("9:16", "16:9", "1:1") else "9:16",
        "prompt": req.prompt.strip(),
        "enhanced_prompt": "",
        "auto_enhance": bool(req.auto_enhance),
        "state": "queued",
        "progress": 0,
        "message": "排隊等待 GPU...",
        "error": None,
        "created_at": time.time(),
        "drive_backed_up": False,
    }
    with jobs_lock:
        jobs_map[job_id] = job
        jobs_order.append(job_id)
    job_queue.put(job_id)
    return serialize_job(job)


@app.post("/api/jobs/i2v")
async def enqueue_i2v(
    prompt: str = Form(...),
    quality: str = Form("fast"),
    aspect_ratio: str = Form("9:16"),
    style_tags: str = Form("[]"),
    auto_enhance: str = Form("true"),
    image: UploadFile = File(...),
    x_access_token: Optional[str] = Header(default=None),
):
    verify_token(x_access_token)
    if not prompt.strip():
        raise HTTPException(status_code=400, detail="提示詞不可為空")
    job_id = uuid.uuid4().hex[:12]
    try:
        raw = await image.read()
        img = Image.open(io.BytesIO(raw))
        img_path = UPLOAD_DIR / f"{job_id}.png"
        img.convert("RGB").save(img_path)
    except Exception:
        raise HTTPException(status_code=400, detail="無法解析上傳的圖片")

    job = {
        "id": job_id,
        "mode": "i2v",
        "quality": "quality" if quality == "quality" else "fast",
        "aspect_ratio": aspect_ratio if aspect_ratio in ("9:16", "16:9", "1:1") else "9:16",
        "prompt": prompt.strip(),
        "enhanced_prompt": "",
        "auto_enhance": auto_enhance.lower() == "true",
        "image_path": str(img_path),
        "state": "queued",
        "progress": 0,
        "message": "排隊等待 GPU...",
        "error": None,
        "created_at": time.time(),
        "drive_backed_up": False,
    }
    with jobs_lock:
        jobs_map[job_id] = job
        jobs_order.append(job_id)
    job_queue.put(job_id)
    return serialize_job(job)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str, x_access_token: Optional[str] = Header(default=None)):
    verify_token(x_access_token)
    with jobs_lock:
        job = jobs_map.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="找不到該任務")
        if job["state"] != "queued":
            raise HTTPException(status_code=400, detail="只能取消尚未開始的排隊任務")
        job["state"] = "cancelled"
        job["message"] = "已取消"
    return {"ok": True}


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str, x_access_token: Optional[str] = Header(default=None)):
    verify_token(x_access_token)
    with jobs_lock:
        job = jobs_map.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="找不到該任務")
        if job["state"] == "running":
            raise HTTPException(status_code=400, detail="無法移除正在執行的任務")
        fp = job.get("file_path")
        ip = job.get("image_path")
        del jobs_map[job_id]
        if job_id in jobs_order:
            jobs_order.remove(job_id)
    for path_str in (fp, ip):
        if path_str and os.path.exists(path_str):
            try:
                os.remove(path_str)
            except Exception:
                pass
    return {"ok": True}


@app.get("/api/video/{job_id}")
def get_video(
    job_id: str,
    token: Optional[str] = Query(default=None),
    x_access_token: Optional[str] = Header(default=None),
):
    verify_token(x_access_token, token)
    with jobs_lock:
        job = jobs_map.get(job_id)
    if not job or job.get("state") != "completed" or not job.get("file_path"):
        raise HTTPException(status_code=404, detail="影片尚未完成或不存在")
    return FileResponse(
        path=job["file_path"],
        media_type="video/mp4",
        filename=job.get("filename", f"video_{job_id}.mp4"),
    )


@app.post("/api/unload")
def api_unload(x_access_token: Optional[str] = Header(default=None)):
    verify_token(x_access_token)
    # With subprocess isolation, GPU & RAM are automatically reclaimed after every job!
    return {"ok": True}


@app.post("/api/shutdown")
def api_shutdown(x_access_token: Optional[str] = Header(default=None)):
    verify_token(x_access_token)
    SHUTDOWN_SENTINEL.write_text("shutdown")
    return {"ok": True, "message": "已送出釋放 Colab 執行階段指令"}
