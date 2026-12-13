# Baseline evidence from supplied Kaggle notebook

- Saved output in original cell index 11: Tesla T4, 4-bit model, initial approach 85/100. Only the baseline observation is reported here; later experiments are outside the scope of the submitted configuration.
- Model: MamayLM-Gemma-3-4B-IT-v1.0; NF4, double quantization, float32 compute. Baseline generation: greedy, 192 new tokens.
- Validation: 100 train rows sampled with seed 772 after excluding earlier validation sets and three few-shot examples.
- Earlier cells implement direct, reasoning, three-shot and zero retry; separate measured scores are not saved. No separate Gemma run or fine-tuning is evidenced.
- The author confirms that the personal submission corresponds to the initial approach. Exact historical output reproduction after refactoring has not been tested on GPU.
