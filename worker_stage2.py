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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quality", choices=["fast", "quality"], required=True)
    parser.add_argument("--mode", choices=["t2v", "i2v"], required=True)
    parser.add_argument("--aspect-ratio", default="9:16")
    parser.add_argument("--tier", choices=["t4", "mid", "high"], default="t4")
    parser.add_argument("--embeds", required=True)
    parser.add_argument("--image", default="")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    dtype = torch.float16 if args.tier == "t4" else torch.bfloat16
    data = torch.load(args.embeds, map_location="cpu")

    from diffusers import (
        CogVideoXDPMScheduler,
        CogVideoXImageToVideoPipeline,
        CogVideoXPipeline,
        LTXImageToVideoPipeline,
        LTXPipeline,
    )

    display_name = (
        f"LTX-Video ({args.mode.upper()})"
        if args.quality == "fast"
        else f"CogVideoX-5B ({args.mode.upper()})"
    )
    emit(12, f"正在載入影片模型 {display_name}（不含 T5，大幅節省 RAM）...")

    seed = int(torch.seed() % (2**31))
    generator = torch.Generator(device="cpu").manual_seed(seed)

    if args.quality == "fast":
        model_id = "Lightricks/LTX-Video"
        pipe_cls = LTXPipeline if args.mode == "t2v" else LTXImageToVideoPipeline
        pipe = pipe_cls.from_pretrained(
            model_id,
            text_encoder=None,
            tokenizer=None,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        pipe.to("cuda")
        pipe.vae.enable_tiling()

        if args.tier == "t4":
            dims = {"9:16": (416, 736), "16:9": (736, 416), "1:1": (512, 512)}
            num_frames = 57
            steps = 25
        else:
            dims = {"9:16": (480, 832), "16:9": (832, 480), "1:1": (640, 640)}
            num_frames = 81
            steps = 35
        width, height = dims.get(args.aspect_ratio, (416, 736))
        fps = 24

        emit(16, "模型就緒，開始 GPU 影片推論...")

        def step_cb(pipe_obj, step_idx, timestep, cb_kwargs):
            pct = 16 + int(((step_idx + 1) / steps) * 76)
            emit(min(pct, 92), f"LTX-Video GPU 推論中（第 {step_idx + 1} / {steps} 步）...")
            return cb_kwargs

        kwargs = {
            "prompt_embeds": data["prompt_embeds"].to("cuda", dtype=dtype),
            "prompt_attention_mask": data["prompt_mask"].to("cuda"),
            "negative_prompt_embeds": data["neg_embeds"].to("cuda", dtype=dtype),
            "negative_prompt_attention_mask": data["neg_mask"].to("cuda"),
            "width": width,
            "height": height,
            "num_frames": num_frames,
            "num_inference_steps": steps,
            "guidance_scale": 3.0,
            "generator": generator,
            "callback_on_step_end": step_cb,
        }
        if args.mode == "i2v" and args.image:
            kwargs["image"] = fit_image(Image.open(args.image), width, height)

        frames = pipe(**kwargs).frames[0]
    else:
        model_id = "THUDM/CogVideoX-5b" if args.mode == "t2v" else "THUDM/CogVideoX-5b-I2V"
        pipe_cls = CogVideoXPipeline if args.mode == "t2v" else CogVideoXImageToVideoPipeline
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
        if args.tier == "high":
            pipe.to("cuda")
        elif args.tier == "mid":
            pipe.enable_model_cpu_offload()
        else:
            pipe.enable_sequential_cpu_offload()
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()

        steps = 30 if args.tier == "t4" else 40
        num_frames = 49
        fps = 8

        emit(16, "模型就緒，開始 CogVideoX-5B 推論...")

        def step_cb(pipe_obj, step_idx, timestep, cb_kwargs):
            pct = 16 + int(((step_idx + 1) / steps) * 76)
            emit(min(pct, 92), f"CogVideoX-5B 推論中（第 {step_idx + 1} / {steps} 步）...")
            return cb_kwargs

        kwargs = {
            "prompt_embeds": data["prompt_embeds"].to("cuda", dtype=dtype),
            "negative_prompt_embeds": data["neg_embeds"].to("cuda", dtype=dtype),
            "num_videos_per_prompt": 1,
            "num_inference_steps": steps,
            "num_frames": num_frames,
            "guidance_scale": 6.0,
            "generator": generator,
            "callback_on_step_end": step_cb,
        }
        if args.mode == "i2v" and args.image:
            kwargs["image"] = fit_image(Image.open(args.image), 720, 480)

        frames = pipe(**kwargs).frames[0]
        frames = postprocess_frames_aspect(frames, args.aspect_ratio)

    emit(95, "正在編碼為手機相容 MP4 (H.264)...")
    save_mp4_mobile(frames, Path(args.out), fps=fps)

    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    emit(100, "生成完成！")


if __name__ == "__main__":
    main()
