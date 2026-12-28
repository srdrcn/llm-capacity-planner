What vLLM 0.36 said when it started, 25 times: seven models on five cards, 4,096 tokens per request, `--max-num-seqs 256`,
`--no-enable-prefix-caching`. `runs` holds the card, the model and the tokens of the line "GPU KV cache size".

Source: [FastGPU, LLM serving speed per GPU](https://huggingface.co/datasets/fastgpu/llm-serving-gpu-benchmarks), the
files `raw/*.jsonl` of 2026-12-26 ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), by way of
<https://fastgpu.co/llm-tokens-per-second>. `cards` holds the memory in MiB `nvidia-smi` shows for each.

`models` holds the settings of each model's config.json that the calculation reads, the bytes of its weights as vLLM loads
them (counted from the headers of its files), and what its format was once seen to add after loading
(`src/planner/weights-verification.ts`). `nvfp4Cache`: started with `--kv-cache-dtype nvfp4` and the search keys in FP8.
