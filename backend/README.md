---
title: Coding AI API
emoji: 🧠
colorFrom: slate
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Coding AI inference API

FastAPI server for the fine-tuned Qwen2.5-Coder-0.5B LoRA adapter.

Required Space secret:
- `ADAPTER_REPO`: Hugging Face model repository ID containing the trained adapter.

Recommended Space secret:
- `API_ACCESS_KEY`: random private key required by the website to call the API.

Optional variables:
- `BASE_MODEL`: defaults to `Qwen/Qwen2.5-Coder-0.5B-Instruct`
- `MAX_INPUT_TOKENS`: defaults to `4096`
