"""MalariaNet API: ResNet18 malaria cell classifier (ONNX) with a Grad-CAM heatmap, plus a project chatbot."""
import base64
import io
import os
from contextlib import asynccontextmanager

import httpx
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

MODEL_PATH = os.environ.get("MODEL_PATH", "model/malaria_resnet18.onnx")
CLASSES = ["Parasitized", "Uninfected"]  # alphabetical, same order as ImageFolder in training
# A cell is flagged as parasitized from this probability, favouring fewer missed infections
THRESHOLD = float(os.environ.get("PARASITIZED_THRESHOLD", "0.35"))
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")

MODEL_FACTS = (
    "MalariaNet classifies blood cell images as Parasitized or Uninfected. "
    "It is a ResNet18 pretrained on ImageNet and fine-tuned with transfer learning in PyTorch "
    "on the NIH malaria cell images dataset (27,558 images, split 70/15/15). "
    "On the held-out test set it reached about 97.2% accuracy and about 96.9% recall on infected cells. "
    "A cell is flagged as parasitized when its infection probability is at least 0.35, which favours "
    "catching infections over avoiding false alarms. "
    "The demo shows a Grad-CAM heatmap of the regions that drove the prediction. "
    "It is an educational project, not a medical diagnostic tool."
)
SYSTEM = f"You are the MalariaNet assistant. Answer only from these facts, in under 80 words. {MODEL_FACTS}"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
session = None


@asynccontextmanager
async def lifespan(_app):
    global session
    if os.path.exists(MODEL_PATH):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(MODEL_PATH, options, providers=["CPUExecutionProvider"])
        print("Model loaded")
    else:
        print(f"Model file not found at {MODEL_PATH}")
    yield


app = FastAPI(title="MalariaNet API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def prepare(image):
    """Resize to 224x224 and normalise exactly like the training pipeline."""
    arr = np.asarray(image.resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0
    return ((arr.transpose(2, 0, 1) - MEAN) / STD)[None]


def heat_array(cam_7x7):
    """ReLU, upsample to 224x224 and scale to [0, 1]."""
    cam = np.maximum(cam_7x7, 0).astype(np.float32)
    cam = np.array(Image.fromarray(cam).resize((224, 224), Image.BILINEAR), dtype=np.float32)
    cam = cam - cam.min()
    return cam / cam.max() if cam.max() > 0 else cam


def colorize(cam):
    """Blue to red heatmap without needing matplotlib."""
    r = np.clip(1.5 - np.abs(4 * cam - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * cam - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * cam - 1), 0, 1)
    return np.stack([r, g, b], axis=-1)


def overlay_png(image, cam):
    base = np.asarray(image.resize((224, 224)), dtype=np.float32) / 255.0
    mixed = np.clip(0.55 * base + 0.45 * colorize(cam), 0, 1)
    buf = io.BytesIO()
    Image.fromarray((mixed * 255).astype(np.uint8)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.get("/")
def root():
    return {"name": "MalariaNet API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": session is not None}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if session is None:
        raise HTTPException(503, "Model is not loaded yet. Please try again shortly.")
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image is too large. Please use one under 5 MB.")
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "That file is not a valid image.")

    logits, cams = session.run(None, {"image": prepare(image)})
    logits = logits[0] - logits[0].max()
    probs = np.exp(logits) / np.exp(logits).sum()
    p_parasitized = float(probs[0])
    index = 0 if p_parasitized >= THRESHOLD else 1

    return {
        "label": CLASSES[index],
        "parasitized_probability": round(p_parasitized, 4),
        "uninfected_probability": round(1 - p_parasitized, 4),
        "threshold": THRESHOLD,
        "heatmap": overlay_png(image, heat_array(cams[0, index])),
    }


class ChatRequest(BaseModel):
    message: str


@app.post("/chat")
async def chat(req: ChatRequest):
    if not GROQ_API_KEY:
        return {"reply": "The assistant is not configured yet."}
    message = req.message.strip()[:500]
    if not message:
        raise HTTPException(400, "Message is empty.")
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            res = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
                json={
                    "model": GROQ_MODEL,
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": message},
                    ],
                    "max_tokens": 1000,
                    "temperature": 0.5,
                },
            )
        if res.status_code != 200:
            print("chat error:", res.status_code, res.text[:300])
            return {"reply": "Sorry, the assistant could not answer right now."}
        reply = (res.json()["choices"][0]["message"].get("content") or "").strip()
        return {"reply": reply or "Sorry, I could not come up with an answer. Please try again."}
    except Exception as exc:  # network error or unexpected response
        print("chat error:", type(exc).__name__, str(exc)[:200])
        return {"reply": "Sorry, the assistant could not answer right now."}
