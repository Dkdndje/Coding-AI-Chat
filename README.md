# Coding AI Chat

A browser-based chat UI for the fine-tuned **Qwen2.5-Coder-0.5B-Instruct** model.

## Architecture

- **Frontend:** static HTML/CSS/JavaScript in `public/`, deployable on GitHub Pages.
- **Inference API:** FastAPI + Transformers + PEFT, deployable as a Docker Space on Hugging Face.
- **Model:** base model `Qwen/Qwen2.5-Coder-0.5B-Instruct` plus the LoRA adapter produced by the independent training workflow.

GitHub Pages only serves static files; it does not run Python or host model inference. The API therefore runs separately.

## 1. Publish the frontend

The GitHub Actions workflow in `.github/workflows/pages.yml` publishes `public/` to GitHub Pages when changes are pushed to `main`.

After the first successful Pages deployment, the site URL will be:

`https://Dkdndje.github.io/Coding-AI-Chat/`

## 2. Deploy the inference API

Create a Hugging Face Space using the Docker SDK and upload this repository's `Dockerfile`, `app.py`, and `requirements.txt`. Add this Space secret:

- `ADAPTER_REPO`: the Hugging Face model repository containing the trained LoRA adapter.

Optional variables:

- `BASE_MODEL`: defaults to `Qwen/Qwen2.5-Coder-0.5B-Instruct`
- `MAX_INPUT_TOKENS`: defaults to `4096`

The adapter must be uploaded to a Hugging Face model repository first. Do not put access tokens in frontend JavaScript or commit them to Git.

## 3. Connect the website

Open the GitHub Pages site, choose **Ayarlar ve bağlantı**, and enter the Space URL, for example `https://your-space-name.hf.space`. Save and test the connection.

The API exposes:

- `GET /health`
- `POST /api/chat`

## Current model evaluation

The training workflow completed 500 LoRA steps. Its automated 10-question smoke exam reported 10/10. This is a small keyword-based smoke test, not a broad benchmark or proof of production-level coding accuracy. See the [training run](https://github.com/Dkdndje/Coding-AI-1B-Independent/actions/runs/47831132730).

## Local API development

```bash
pip install -r requirements.txt
export ADAPTER_REPO="your-huggingface-username/your-adapter-repo"
uvicorn app:app --host 0.0.0.0 --port 7860
```

The model is loaded into CPU memory by default. Inference speed depends on the Space hardware and queue load.
