import os
from contextlib import asynccontextmanager
from typing import List, Literal
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-Coder-0.5B-Instruct")
ADAPTER_REPO = os.getenv("ADAPTER_REPO", "")
MAX_INPUT_TOKENS = int(os.getenv("MAX_INPUT_TOKENS", "4096"))

tokenizer = None
model = None
adapter_loaded = False

@asynccontextmanager
async def lifespan(app: FastAPI):
    global tokenizer, model, adapter_loaded
    if not ADAPTER_REPO:
        raise RuntimeError("Set ADAPTER_REPO to the Hugging Face repository containing the fine-tuned LoRA adapter.")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base, ADAPTER_REPO)
    model.eval()
    adapter_loaded = True
    yield
    model = None
    tokenizer = None

app = FastAPI(title="Coding AI inference API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=16000)

class ChatRequest(BaseModel):
    messages: List[Message] = Field(min_length=1, max_length=30)
    max_new_tokens: int = Field(default=512, ge=16, le=1024)
    temperature: float = Field(default=0.35, ge=0.0, le=1.5)

@app.get("/health")
def health():
    return {"ok": True, "adapter_loaded": adapter_loaded, "base_model": BASE_MODEL}

@app.post("/api/chat")
def chat(req: ChatRequest):
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model is still loading.")
    messages = [m.model_dump() for m in req.messages]
    try:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_INPUT_TOKENS)
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=req.max_new_tokens,
                do_sample=req.temperature > 0,
                temperature=max(req.temperature, 0.01),
                top_p=0.9,
                repetition_penalty=1.08,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )
        answer = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return {"answer": answer}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {type(exc).__name__}: {exc}")
