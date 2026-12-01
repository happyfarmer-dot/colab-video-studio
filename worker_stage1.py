import argparse
import gc
import json
import sys
import torch


def emit(progress: int, message: str):
    print("PROGRESS:" + json.dumps({"progress": progress, "message": message}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    emit(6, "正在獨立子程序載入 4-bit T5 文字編碼器...")

    from transformers import BitsAndBytesConfig, T5EncoderModel, T5Tokenizer

    tokenizer = T5Tokenizer.from_pretrained(args.model_id, subfolder="tokenizer")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
    )
    text_encoder = T5EncoderModel.from_pretrained(
        args.model_id,
        subfolder="text_encoder",
        quantization_config=bnb_cfg,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    text_encoder.eval()

    emit(9, "正在將提示詞編碼為向量...")
    max_len = 128 if "LTX" in args.model_id else 226

    def _encode(text: str):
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
            embeds = text_encoder(input_ids, attention_mask=attn_mask)[0].to(dtype=dtype).cpu()
        return embeds, attn_mask.cpu()

    prompt_embeds, prompt_mask = _encode(args.prompt)
    neg_embeds, neg_mask = _encode(args.negative_prompt)

    torch.save(
        {
            "prompt_embeds": prompt_embeds,
            "prompt_mask": prompt_mask,
            "neg_embeds": neg_embeds,
            "neg_mask": neg_mask,
        },
        args.out,
    )

    del text_encoder
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    emit(11, "文字編碼完成，已釋放編碼器記憶體...")


if __name__ == "__main__":
    main()
