# Coding AI Chat

Browser chat for the fine-tuned **Qwen2.5-Coder-0.5B-Instruct** model.

## Architecture

- Frontend: static HTML/CSS/JavaScript in `public/`, deployed with GitHub Pages.
- Inference API: FastAPI + Transformers + PEFT in `backend/`, deployed as a Docker Space on Hugging Face.
- Model: Qwen2.5-Coder-0.5B-Instruct plus the LoRA adapter from the independent training workflow.

GitHub Pages only serves static files; it cannot run Python or host model inference. The model runs separately.

## Frontend

GitHub Actions publishes `public/` to GitHub Pages on pushes to `main`.

Website: https://dkdndje.github.io/Coding-AI-Chat/

## Deploy the model API

1. Create a Hugging Face model repository and upload the LoRA adapter files produced by [training run #9](https://github.com/Dkdndje/Coding-AI-1B-Independent/actions/runs/47831132730).
2. Create a Hugging Face Space with the **Docker** SDK.
3. Upload the contents of `backend/` to the Space root.
4. Add these Space variables/secrets:
   - `ADAPTER_REPO`: model repository ID containing the trained adapter.
   - `API_ACCESS_KEY`: a long random key you choose (recommended).
   - `BASE_MODEL`: optional; defaults to `Qwen/Qwen2.5-Coder-0.5B-Instruct`.
5. Wait for the Space to finish loading the model.

The Space's Docker configuration is in `backend/README.md`. The app loads the base model and applies the fine-tuned LoRA adapter.

## Connect the site

Open the website, select **Ayarlar ve bağlantı**, and enter:
- API URL: `https://your-space-name.hf.space`
- API key: the same value configured as `API_ACCESS_KEY`.

The key is stored only in your browser's local storage; never commit it to Git or place it in frontend source code.

API endpoints: `GET /health`, `POST /api/chat`.

## Evaluation note

Run #9 completed 500 LoRA steps, with train loss 0.607 and validation loss 0.611. Its 10-question automated smoke exam scored 10/10. That is a small keyword-based smoke test, not a broad benchmark or proof of production-level coding accuracy.
