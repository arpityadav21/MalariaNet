"""Train the MalariaNet classifier on Google Colab (Runtime > Change runtime type > T4 GPU).

Run in a Colab cell:   !pip -q install kagglehub scikit-learn
then paste this whole file into a cell and run it.
Outputs: best_resnet18_malaria.pth and metrics.json (both are downloaded at the end).
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, models, transforms

EPOCHS = int(os.environ.get("EPOCHS", 6))
BATCH = int(os.environ.get("BATCH", 64))
LR = float(os.environ.get("LR", 3e-4))
PRETRAINED = os.environ.get("PRETRAINED", "1") == "1"
THRESHOLD = 0.35  # flag as parasitized from this probability, favouring fewer missed infections
SEED = 42
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_data_dir():
    if os.environ.get("DATA_DIR"):
        return os.environ["DATA_DIR"]
    try:
        import kagglehub
        path = kagglehub.dataset_download("iarunava/cell-images-for-detecting-malaria")
    except Exception as err:
        print("Kaggle download failed:", err, "\nTrying the NIH download instead...")
        os.system("wget -q https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip -O cell_images.zip "
                  "&& unzip -q -o cell_images.zip -d nih")
        path = "nih"
    # use the deepest folder that holds both class folders, so no extra class gets picked up
    return max((r for r, d, _ in os.walk(path) if "Parasitized" in d and "Uninfected" in d), key=len)


data_dir = find_data_dir()
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(),
                               transforms.RandomRotation(10), transforms.ToTensor(), norm])
eval_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), norm])

train_full = datasets.ImageFolder(data_dir, train_tf)
eval_full = datasets.ImageFolder(data_dir, eval_tf)
assert train_full.classes == ["Parasitized", "Uninfected"], train_full.classes
n = len(train_full)
n_train, n_val = int(0.70 * n), int(0.15 * n)
split = random_split(range(n), [n_train, n_val, n - n_train - n_val], generator=torch.Generator().manual_seed(SEED))
print(f"Images: {n}  train/val/test: {[len(s) for s in split]}  device: {device}")

workers = 2 if device.type == "cuda" else 0
train_dl = DataLoader(Subset(train_full, list(split[0])), BATCH, shuffle=True, num_workers=workers)
val_dl = DataLoader(Subset(eval_full, list(split[1])), BATCH, num_workers=workers)
test_dl = DataLoader(Subset(eval_full, list(split[2])), BATCH, num_workers=workers)

torch.manual_seed(SEED)
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if PRETRAINED else None)
model.fc = nn.Linear(model.fc.in_features, 2)
model.to(device)
loss_fn = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=LR)


def accuracy(dl):
    model.eval()
    right = 0
    with torch.no_grad():
        for x, y in dl:
            right += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
    return 100 * right / len(dl.dataset)


best = -1.0
for epoch in range(1, EPOCHS + 1):
    model.train()
    total = 0.0
    for x, y in train_dl:
        opt.zero_grad()
        loss = loss_fn(model(x.to(device)), y.to(device))
        loss.backward()
        opt.step()
        total += loss.item()
    val_acc = accuracy(val_dl)
    print(f"Epoch {epoch}/{EPOCHS}  train loss {total / len(train_dl):.4f}  val acc {val_acc:.2f}%")
    if val_acc > best:
        best = val_acc
        torch.save(model.state_dict(), "best_resnet18_malaria.pth")

model.load_state_dict(torch.load("best_resnet18_malaria.pth", map_location=device, weights_only=True))
model.eval()
probs, labels = [], []
with torch.no_grad():
    for x, y in test_dl:
        probs.extend(torch.softmax(model(x.to(device)), dim=1)[:, 0].cpu().numpy())
        labels.extend(y.numpy())
probs, labels = np.array(probs), np.array(labels)

metrics = {"best_val_accuracy": round(best, 2), "test_images": int(len(labels))}
for name, t in (("threshold_0.50", 0.5), ("threshold_0.35", THRESHOLD)):
    preds = np.where(probs >= t, 0, 1)
    cm = confusion_matrix(labels, preds)
    print(f"\n=== Test set at {name} ===\n{cm}")
    print(classification_report(labels, preds, target_names=["Parasitized", "Uninfected"], digits=4))
    rep = classification_report(labels, preds, target_names=["Parasitized", "Uninfected"], output_dict=True)
    metrics[name] = {
        "accuracy": round(100 * rep["accuracy"], 2),
        "parasitized_recall": round(100 * rep["Parasitized"]["recall"], 2),
        "parasitized_precision": round(100 * rep["Parasitized"]["precision"], 2),
        "confusion_matrix": cm.tolist(),
    }
json.dump(metrics, open("metrics.json", "w"), indent=2)
print("\n", json.dumps(metrics, indent=2))

try:
    from google.colab import files
    files.download("best_resnet18_malaria.pth")
    files.download("metrics.json")
except ImportError:
    pass
