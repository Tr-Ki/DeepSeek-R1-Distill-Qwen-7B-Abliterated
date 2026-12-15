import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def main():
    parser = argparse.ArgumentParser(description="Run inference on abliterated DeepSeek-R1-Distill-Qwen-7B")
    parser.add_argument("--model-path", required=True, help="Local path or Hugging Face repo ID")
    parser.add_argument("--prompt", required=True, help="User prompt")
    parser.add_argument("--max-new-tokens", type=int, default=1500)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.float16,
        device_map="auto",
    )

    messages = [{"role": "user", "content": args.prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        temperature=0.6,
        top_p=0.9,
        repetition_penalty=args.repetition_penalty,
        do_sample=True,
    )
    print(tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True))

if __name__ == "__main__":
    main()
