import gc
import io
import json
import os
import queue
import shutil
import threading
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import imageio
import numpy as np
import torch
from PIL import Image, ImageOps
from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

try:
    from deep_translator import GoogleTranslator
except Exception:
    GoogleTranslator = None

app = FastAPI(title="Colab Video Studio v2 Backend")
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
SHUTDOWN_SENTINEL = Path("/tmp/cvs_shutdown_request")

OUTPUT_DIR = Path("/tmp/cvs_outputs")
UPLOAD_DIR = Path("/tmp/cvs_uploads")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def detect_gpu_profile() -> dict:
    if not torch.cuda.is_available():
        return {
            "gpu_name": "CPU (未偵測到 GPU)",
            "vram_total_gb": 0.0,
            "gpu_tier": "cpu",
            "precision_label": "CPU 模式",
        }
    props = torch.cuda.get_device_properties(0)
    total_gb = round(props.total_memory / (1024**3), 1)
    name = props.name
    if total_gb >= 36:
        tier = "high"
        label = "A100/高階 BF16 滿血"
    elif total_gb >= 20:
        tier = "mid"
        label = "L4/24GB 加速最佳化"
    else:
        tier = "t4"
        label = "T4/15GB 低記憶體防爆最佳化"
    return {
        "gpu_name": name,
        "vram_total_gb": total_gb,
        "gpu_tier": tier,
        "precision_label": label,
    }


GPU_PROFILE = detect_gpu_profile()

# State
jobs_lock = threading.Lock()
jobs_map: Dict[str, dict] = {}
jobs_order: List[str] = []
job_queue: "queue.Queue[str]" = queue.Queue()

pipeline_lock = threading.Lock()
current_pipe_key: Optional[str] = None
current_pipe = None
worker_busy = False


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
    if auto_enhance:
        return f"{translated}, high detail, smooth natural motion, crisp focus, high quality video"
    return translated


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def unload_pipeline():
    global current_pipe_key, current_pipe
    with pipeline_lock:
        if current_pipe is not None:
            del current_pipe
            current_pipe = None
            current_pipe_key = None
            free_memory()


def update_job(job_id: str, **kwargs):
    with jobs_lock:
        if job_id in jobs_map:
            jobs_map[job_id].update(kwargs)


def encode_prompt_low_ram(model_id: str, prompt: str, negative_prompt: Optional[str], dtype, job_id: str):
    """
    Two-stage low-RAM encoder:
    Loads T5 text_encoder in 4-bit directly on GPU (~2.8GB VRAM, ~1GB RAM),
    encodes prompt embeddings, then immediately frees T5 before loading the video transformer.
    This prevents Colab T4's 12.7GB System RAM OOM crash!
    """
    from transformers import BitsAndBytesConfig, T5EncoderModel, T5Tokenizer

    update_job(job_id, progress=7, message="正在載入文字編碼器（低記憶體防爆模式）...")
    tokenizer = T5Tokenizer.from_pretrained(model_id, subfolder="tokenizer")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
    )
    text_encoder = T5EncoderModel.from_pretrained(
        model_id,
        subfolder="text_encoder",
        quantization_config=bnb_cfg,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    text_encoder.eval()

    def _encode(text: str, max_len: int):
        inputs = tokenizer(
            text,
            padding="max_length",
            max_length=max_len,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        )
        input_ids = inputs.input_ids.to("cuda")
        attn_mask = inputs.attention_mask.to("cuda")
        with torch.no_grad():
            embeds = text_encoder(input_ids, attention_mask=attn_mask)[0].to(dtype=dtype)
        return embeds, attn_mask

    max_len = 128 if "LTX" in model_id else 226
    prompt_embeds, prompt_mask = _encode(prompt, max_len)
    neg_embeds, neg_mask = (None, None)
    if negative_prompt is not None:
        neg_embeds, neg_mask = _encode(negative_prompt, max_len)

    del text_encoder
    del tokenizer
    free_memory()
    return prompt_embeds, prompt_mask, neg_embeds, neg_mask


def load_video_pipeline(quality: str, mode: str, dtype, job_id: str):
    global current_pipe_key, current_pipe
    pipe_key = f"{quality}:{mode}"

    with pipeline_lock:
        if current_pipe_key == pipe_key and current_pipe is not None:
            return current_pipe

    display_name = {
        "fast:t2v": "LTX-Video (T2V)",
        "fast:i2v": "LTX-Video (I2V)",
        "quality:t2v": "CogVideoX-5B (T2V)",
        "quality:i2v": "CogVideoX-5B (I2V)",
    }[pipe_key]

    update_job(job_id, progress=10, message=f"正在載入影片生成模型 {display_name}...")
    unload_pipeline()

    from diffusers import (
        CogVideoXDPMScheduler,
        CogVideoXImageToVideoPipeline,
        CogVideoXPipeline,
        LTXImageToVideoPipeline,
        LTXPipeline,
    )

    tier = GPU_PROFILE["gpu_tier"]

    if quality == "fast":
        model_id = "Lightricks/LTX-Video"
        pipe_cls = LTXPipeline if mode == "t2v" else LTXImageToVideoPipeline
        # text_encoder=None saves ~9.5GB System RAM and ~9.5GB VRAM!
        pipe = pipe_cls.from_pretrained(
            model_id,
            text_encoder=None,
            tokenizer=None,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        pipe.to("cuda")
        pipe.vae.enable_tiling()
    else:
        model_id = "THUDM/CogVideoX-5b" if mode == "t2v" else "THUDM/CogVideoX-5b-I2V"
        pipe_cls = CogVideoXPipeline if mode == "t2v" else CogVideoXImageToVideoPipeline
        pipe = pipe_cls.from_pretrained(
            model_id,
            text_encoder=None,
            tokenizer=None,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        pipe.scheduler = CogVideoXDPMScheduler.from_config(
            pipe.scheduler.config, timestep_spacing="trailing"
        )
        if tier == "high":
            pipe.to("cuda")
        elif tier == "mid":
            pipe.enable_model_cpu_offload()
        else:
            pipe.enable_sequential_cpu_offload()
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()

    with pipeline_lock:
        current_pipe_key = pipe_key
        current_pipe = pipe

    return pipe


def fit_image(img: Image.Image, width: int, height: int) -> Image.Image:
    return ImageOps.fit(img.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS)


def postprocess_frames_aspect(frames, aspect_ratio: str):
    if aspect_ratio == "16:9":
        return frames
    out = []
    for frame in frames:
        pil = frame if isinstance(frame, Image.Image) else Image.fromarray(np.asarray(frame))
        if aspect_ratio == "1:1":
            cropped = ImageOps.fit(pil, (480, 480), method=Image.Resampling.LANCZOS)
        elif aspect_ratio == "9:16":
            cropped = ImageOps.fit(pil, (480, 848), method=Image.Resampling.LANCZOS)
        else:
            cropped = pil
        out.append(cropped)
    return out


def save_mp4_mobile(frames, out_path: Path, fps: int):
    try:
        writer = imageio.get_writer(
            str(out_path),
            fps=fps,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=1,
            quality=8,
        )
        for frame in frames:
            arr = np.asarray(frame)
            if arr.dtype != np.uint8:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            writer.append_data(arr)
        writer.close()
    except Exception:
        from diffusers.utils import export_to_video
        export_to_video(frames, str(out_path), fps=fps)


def process_job(job_id: str):
    global worker_busy
    with jobs_lock:
        job = jobs_map.get(job_id)
        if not job or job["state"] == "cancelled":
            return
        job["state"] = "running"
        job["started_at"] = time.time()
        job["progress"] = 2
        job["message"] = "正在翻譯與最佳化提示詞..."

    worker_busy = True
    try:
        enhanced = translate_and_enhance(job["prompt"], job["auto_enhance"])
        update_job(job_id, enhanced_prompt=enhanced, progress=4)

        quality = job["quality"]
        mode = job["mode"]
        aspect = job["aspect_ratio"]
        tier = GPU_PROFILE["gpu_tier"]
        dtype = torch.float16 if tier == "t4" else torch.bfloat16

        model_id = (
            "Lightricks/LTX-Video"
            if quality == "fast"
            else ("THUDM/CogVideoX-5b" if mode == "t2v" else "THUDM/CogVideoX-5b-I2V")
        )
        neg_prompt = (
            "worst quality, inconsistent motion, blurry, jittery, distorted"
            if quality == "fast"
            else ""
        )

        # Free video model first if switching or on T4 so T5 4-bit has clean VRAM
        if tier == "t4":
            unload_pipeline()

        prompt_embeds, prompt_mask, neg_embeds, neg_mask = encode_prompt_low_ram(
            model_id, enhanced, neg_prompt, dtype, job_id
        )

        pipe = load_video_pipeline(quality, mode, dtype, job_id)
        update_job(job_id, progress=14, message="模型就緒，開始 GPU 影片推論...")

        seed = int(torch.seed() % (2**31))
        generator = torch.Generator(device="cpu").manual_seed(seed)

        if quality == "fast":
            if tier == "t4":
                dims = {"9:16": (416, 736), "16:9": (736, 416), "1:1": (512, 512)}
                num_frames = 57
                steps = 25
            else:
                dims = {"9:16": (480, 832), "16:9": (832, 480), "1:1": (640, 640)}
                num_frames = 81
                steps = 35
            width, height = dims.get(aspect, (416, 736))
            fps = 24

            def step_cb(pipe_obj, step_idx, timestep, cb_kwargs):
                pct = 14 + int(((step_idx + 1) / steps) * 78)
                update_job(
                    job_id,
                    progress=min(pct, 92),
                    message=f"LTX-Video GPU 推論中（第 {step_idx + 1} / {steps} 步）...",
                )
                return cb_kwargs

            kwargs = {
                "prompt_embeds": prompt_embeds,
                "prompt_attention_mask": prompt_mask,
                "negative_prompt_embeds": neg_embeds,
                "negative_prompt_attention_mask": neg_mask,
                "width": width,
                "height": height,
                "num_frames": num_frames,
                "num_inference_steps": steps,
                "guidance_scale": 3.0,
                "generator": generator,
                "callback_on_step_end": step_cb,
            }
            if mode == "i2v":
                img_path = Path(job["image_path"])
                kwargs["image"] = fit_image(Image.open(img_path), width, height)

            frames = pipe(**kwargs).frames[0]
        else:
            steps = 30 if tier == "t4" else 40
            num_frames = 49
            fps = 8

            def step_cb(pipe_obj, step_idx, timestep, cb_kwargs):
                pct = 14 + int(((step_idx + 1) / steps) * 78)
                update_job(
                    job_id,
                    progress=min(pct, 92),
                    message=f"CogVideoX-5B 推論中（第 {step_idx + 1} / {steps} 步）...",
                )
                return cb_kwargs

            kwargs = {
                "prompt_embeds": prompt_embeds,
                "negative_prompt_embeds": neg_embeds,
                "num_videos_per_prompt": 1,
                "num_inference_steps": steps,
                "num_frames": num_frames,
                "guidance_scale": 6.0,
                "generator": generator,
                "callback_on_step_end": step_cb,
            }
            if mode == "i2v":
                img_path = Path(job["image_path"])
                kwargs["image"] = fit_image(Image.open(img_path), 720, 480)

            frames = pipe(**kwargs).frames[0]
            frames = postprocess_frames_aspect(frames, aspect)

        update_job(job_id, progress=95, message="正在編碼為手機相容 MP4 (H.264)...")
        ts = time.strftime("%Y%m%d_%H%M%S")
        filename = f"cvs_{quality}_{mode}_{ts}_{job_id[:6]}.mp4"
        out_path = OUTPUT_DIR / filename
        save_mp4_mobile(frames, out_path, fps=fps)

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
            message="生成失敗",
            completed_at=time.time(),
        )
    finally:
        worker_busy = False
        free_memory()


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
    vram_used = 0.0
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        vram_used = round((total_b - free_b) / (1024**3), 1)
    model_names = {
        "fast:t2v": "LTX-Video (T2V)",
        "fast:i2v": "LTX-Video (I2V)",
        "quality:t2v": "CogVideoX-5B (T2V)",
        "quality:i2v": "CogVideoX-5B (I2V)",
    }
    return {
        "status": "ok",
        "gpu_name": GPU_PROFILE["gpu_name"],
        "gpu_tier": GPU_PROFILE["gpu_tier"],
        "precision_label": GPU_PROFILE["precision_label"],
        "vram_total_gb": GPU_PROFILE["vram_total_gb"],
        "vram_used_gb": vram_used,
        "uptime_sec": int(time.time() - START_TIME),
        "loaded_model": model_names.get(current_pipe_key) if current_pipe_key else None,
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
    if worker_busy:
        raise HTTPException(status_code=409, detail="GPU 正在運算中，請等目前影片完成後再清空")
    unload_pipeline()
    return {"ok": True}


@app.post("/api/shutdown")
def api_shutdown(x_access_token: Optional[str] = Header(default=None)):
    verify_token(x_access_token)
    SHUTDOWN_SENTINEL.write_text("shutdown")
    return {"ok": True, "message": "已送出釋放 Colab 執行階段指令"}
