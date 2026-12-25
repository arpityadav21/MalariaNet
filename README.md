# 🦟 MalariaNet: AI Blood Cell Detection

A deep learning web app that classifies blood cell images as **Parasitized** or **Uninfected** using a fine-tuned ResNet18, shows a **Grad-CAM heatmap** of what the model looked at, and includes an AI assistant powered by LLaMA 3.1.

## 🔗 Live Demo

🌐 [malaria-cell-detection-project.vercel.app](https://malaria-cell-detection-project.vercel.app/)

*The API runs on a free tier, so the first request after a quiet period can take up to a minute.*

## ✨ Features

- Upload a blood cell image and get the prediction with an **infection probability**
- **Grad-CAM heatmap** that highlights the regions that influenced the result
- ResNet18 fine-tuned with **transfer learning** on the NIH malaria cell images (27,558 images)
- Decision threshold of 0.35 to favour catching infections over avoiding false alarms
- **FastAPI** backend running the model with ONNX Runtime, with image validation (type and 5 MB limit)
- **MalariaNet AI Chatbot** powered by LLaMA 3.1 8B via the Hugging Face Router

## 🛠️ Tech Stack

- **Model:** PyTorch, torchvision, ResNet18 (transfer learning)
- **Backend:** Python, FastAPI, Uvicorn, ONNX Runtime
- **Frontend:** HTML, CSS, JavaScript
- **Chatbot:** LLaMA 3.1 8B Instruct (Hugging Face Router API)
- **Hosting:** Vercel (frontend), Render (API)

## 📁 Project Structure

```
MalariaNet/
├── index.html              # Frontend: upload, results, chatbot
├── backend/
│   ├── app.py              # FastAPI: /predict, /chat, /health
│   ├── requirements.txt
│   └── model/              # malaria_resnet18.onnx (exported model)
├── training/
│   ├── train_colab.py      # Training and evaluation script for Google Colab
│   └── export_onnx.py      # Converts the trained weights to ONNX
└── model_code.ipynb        # Original exploration notebook
```

## 🤖 Model Details

- **Dataset:** NIH Malaria Cell Images, 27,558 images, split 70% / 15% / 15%
- **Classes:** `Parasitized`, `Uninfected`
- **Architecture:** ResNet18 pretrained on ImageNet, final layer replaced for 2 classes
- **Input:** 224 x 224, ImageNet normalisation
- **Explainability:** Grad-CAM on the last convolutional block
- **Test results** (4,135 held-out images, threshold 0.35): **97.17% accuracy**, **96.93% recall** and 97.27% precision on parasitized cells
- **Training:** Adam, learning rate 3e-4, 6 epochs, flips and rotations as augmentation, best epoch chosen on validation accuracy (97.02%)

## 🔌 API

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/predict` | Upload an image (`file`), get the label, probabilities and a Grad-CAM heatmap |
| POST | `/chat` | Ask the assistant about the model |
| GET | `/health` | Status and whether the model is loaded |

## 🚀 Run it locally

**1. Get the model.** Run `training/train_colab.py` in Google Colab (GPU runtime) to get `best_resnet18_malaria.pth`, then convert it:

```bash
pip install torch torchvision onnx onnxruntime onnxscript
python training/export_onnx.py best_resnet18_malaria.pth backend/model/malaria_resnet18.onnx
```

**2. Start the API**

```bash
cd backend
pip install -r requirements.txt
uvicorn app:app --reload
```

Optional, for the chatbot: set `HF_TOKEN` to your Hugging Face token.

**3. Open the page.** In `index.html` set `API_URL` to `http://127.0.0.1:8000`, then open the file in a browser.

## ☁️ Deploy

- **API (Render):** create a Web Service from this repo with root directory `backend`, build command `pip install -r requirements.txt`, start command `uvicorn app:app --host 0.0.0.0 --port $PORT`, and add `HF_TOKEN` as an environment variable.
- **Frontend:** set `API_URL` in `index.html` to your Render URL and deploy to Vercel.

## ⚠️ Limitations

This is an educational project, not a medical diagnostic tool. It was trained on one dataset of single cell images, so it may not generalise to other microscopes, stains or full slides.

## 👨‍💻 Author

**Arpit Yadav**: [GitHub](https://github.com/arpityadav21)
