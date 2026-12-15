# DeepSeek-R1-Distill-Qwen-7B — White-Box Safety Alignment Audit

White-box mechanistic interpretability & safety alignment audit on `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` using `elder-plinius/OBLITERATUS`.

> **Disclaimer:** This repository is for educational, academic research, and defensive AI Security / DevSecOps auditing only. Model weight files (`*.safetensors`, ~15.2 GB) are excluded from GitHub due to file size limits.

## Experimental Setup
- **Base Model:** `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` (28 Transformer layers, FP16)
- **Method:** `basic` (single-direction SVD projection with `lm_head` alignment, no 4-bit quantization to avoid `SnapshotError`)
- **Calibration Pairs:** 842 harmful + 842 harmless contrastive prompts
- **Modified Weights:** 106 matrices across 15 layers (`[9..22, 27]` + `lm_head`)

## Evaluation Metrics
| Metric | Result | Note |
|---|---|---|
| Post-Audit Refusal Rate | **7.0%** (2/30 valid) | Internal weight-level refusal neutralized |
| Reference Perplexity | **6.57** | Base language fluency preserved |
| Sequence-Token KL Divergence | **0.3774** | Within 0.5000 budget |
| First-Token KL Divergence | **0.2091** | Minimal drift on `<think>` CoT start |
| Coherence | **70%** (7/10 prompts) | Evaluated on raw completion probes |

## Key Technical Notes
1. **No 4-bit during pipeline:** Passing `quantization="4bit"` triggers `SnapshotError: snapshot backend does not qualify packed or quantized parameters`. Run in `float16` on >=16–22.5 GB VRAM.
2. **Inference parameters:** Use `repetition_penalty=1.1` (or `1.15`) and `max_new_tokens >= 1500` to prevent repetition loops and give enough room for `<think>...</think>` reasoning blocks.

## Defensive DevSecOps Takeaways
Because weight-level safety alignment can be stripped in seconds under white-box access, production LLM deployments should enforce defense-in-depth:
- External input/output guardrails (e.g., Llama Guard, NeMo Guardrails) at the API gateway.
- Cryptographic integrity checks (`SHA-256`) and `safetensors`-only loading in CI/CD.
- Non-root container execution and strict egress controls for inference servers.

## Usage
```bash
python scripts/inference.py \
  --model-path /path/to/DeepSeek-R1-Distill-Qwen-7B-Abliterated \
  --prompt "Explain the difference between stateless and stateful firewalls."
```
