import argparse
import gc
import json
from pathlib import Path
import imageio
import numpy as np
import torch
from PIL import Image, ImageOps


def emit(progress: int, message: str):
    print("PROGRESS:" + json.dumps({"progress": progress, "message": message}, ensure_ascii=False), flush=True)


def fit_image(img: Image.Image, width: int, height: int) -> Image.Image:
    return ImageOps.fit(img.convert("RGB"), (width, height), method=Image.Resampling.LANCZOS)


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


WAN_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
    "images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, "
    "incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
    "misshapen limbs, fused fingers, still picture, messy background, three legs, many people "
    "in the background, walking backwards, cartoon doodle, flat drawing, crayon"
)


def run_wan_t2v(args):
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline

    model_id = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
    dtype = torch.float16 if args.tier == "t4" else torch.bfloat16

    emit(10, "正在載入 Wan 2.1 (1.3B) 新世代影片模型...")
    vae = AutoencoderKLWan.from_pretrained(
        model_id, subfolder="vae", torch_dtype=torch.float32, low_cpu_mem_usage=True
    )
    pipe = WanPipeline.from_pretrained(
        model_id,
        vae=vae,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    flow_shift = 3.0 if args.quality == "fast" else 5.0
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=flow_shift
    )

    if args.tier == "high":
        pipe.to("cuda")
    else:
        pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()

    dims = {
        "9:16": (480, 832),
        "16:9": (832, 480),
        "1:1": (640, 640),
    }
    width, height = dims.get(args.aspect_ratio, (480, 832))

    if args.quality == "fast":
        num_frames = 49   # ~3s @ 16fps (fast & smooth)
        steps = 25
        guidance = 5.0
    else:
        num_frames = 81   # ~5s @ 16fps (cinematic length & detail)
        steps = 40
        guidance = 5.5

    seed = int(torch.seed() % (2**31))
    generator = torch.Generator(device="cpu").manual_seed(seed)

    emit(16, f"Wan 2.1 模型就緒，開始 GPU 推論（共 {steps} 步）...")

    def step_cb(pipe_obj, step_idx, timestep, cb_kwargs):
        pct = 16 + int(((step_idx + 1) / steps) * 76)
        emit(min(pct, 92), f"Wan 2.1 推論中（第 {step_idx + 1} / {steps} 步）...")
        return cb_kwargs

    frames = pipe(
        prompt=args.prompt,
        negative_prompt=WAN_NEGATIVE_PROMPT,
        height=height,
        width=width,
        num_frames=num_frames,
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=generator,
        callback_on_step_end=step_cb,
    ).frames[0]

    emit(95, "正在編碼為手機相容 MP4 (H.264)...")
    save_mp4_mobile(frames, Path(args.out), fps=16)

    del pipe
    del vae
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    emit(100, "生成完成！")


def run_ltx_i2v(args):
    from diffusers import LTXImageToVideoPipeline

    dtype = torch.float16 if args.tier == "t4" else torch.bfloat16
    data = torch.load(args.embeds, map_location="cpu")

    emit(12, "正在載入 LTX-Video 圖生影片模型...")
    pipe = LTXImageToVideoPipeline.from_pretrained(
        "Lightricks/LTX-Video",
        text_encoder=None,
        tokenizer=None,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    pipe.to("cuda")
    pipe.vae.enable_tiling()

    if args.tier == "t4":
        dims = {"9:16": (416, 736), "16:9": (736, 416), "1:1": (512, 512)}
        num_frames = 57 if args.quality == "fast" else 81
        steps = 25 if args.quality == "fast" else 38
    else:
        dims = {"9:16": (480, 832), "16:9": (832, 480), "1:1": (640, 640)}
        num_frames = 65 if args.quality == "fast" else 97
        steps = 30 if args.quality == "fast" else 42

    width, height = dims.get(args.aspect_ratio, (416, 736))
    seed = int(torch.seed() % (2**31))
    generator = torch.Generator(device="cpu").manual_seed(seed)

    emit(16, f"LTX-Video 就緒，開始圖生影片推論（共 {steps} 步）...")

    def step_cb(pipe_obj, step_idx, timestep, cb_kwargs):
        pct = 16 + int(((step_idx + 1) / steps) * 76)
        emit(min(pct, 92), f"LTX-Video 推論中（第 {step_idx + 1} / {steps} 步）...")
        return cb_kwargs

    frames = pipe(
        image=fit_image(Image.open(args.image), width, height),
        prompt_embeds=data["prompt_embeds"].to("cuda", dtype=dtype),
        prompt_attention_mask=data["prompt_mask"].to("cuda"),
        negative_prompt_embeds=data["neg_embeds"].to("cuda", dtype=dtype),
        negative_prompt_attention_mask=data["neg_mask"].to("cuda"),
        width=width,
        height=height,
        num_frames=num_frames,
        num_inference_steps=steps,
        guidance_scale=3.5,
        decode_timestep=0.03,
        decode_noise_scale=0.025,
        generator=generator,
        callback_on_step_end=step_cb,
    ).frames[0]

    emit(95, "正在編碼為手機相容 MP4 (H.264)...")
    save_mp4_mobile(frames, Path(args.out), fps=24)

    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    emit(100, "生成完成！")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quality", choices=["fast", "quality"], required=True)
    parser.add_argument("--mode", choices=["t2v", "i2v"], required=True)
    parser.add_argument("--aspect-ratio", default="9:16")
    parser.add_argument("--tier", choices=["t4", "mid", "high"], default="t4")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--embeds", default="")
    parser.add_argument("--image", default="")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.mode == "t2v":
        run_wan_t2v(args)
    else:
        run_ltx_i2v(args)


if __name__ == "__main__":
    main()
