"""Proje genelinde kullanılan sabitler ve yollar."""
import os
from pathlib import Path

# Keras 3 backend'i: Windows'ta GPU desteği için PyTorch kullanıyoruz.
os.environ.setdefault("KERAS_BACKEND", "torch")

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "Rice Leaf Disease"
SPLIT_DIR = ROOT / "data" / "splits"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
METRIC_DIR = RESULTS_DIR / "metrics"

CLASS_NAMES = ["Bacterialblight", "Blast", "Brownspot", "Tungro"]
NUM_CLASSES = len(CLASS_NAMES)

SEED = 42
SPLIT_RATIOS = {"train": 0.70, "val": 0.10, "test": 0.20}

# Giriş boyutları (raporda gerekçelendirilecek)
CNN_IMG_SIZE = 128   # özel CNN: hızlı eğitim + HPO maliyeti düşük
TL_IMG_SIZE = 224    # transfer learning: ImageNet ön-eğitim çözünürlüğü

for d in (SPLIT_DIR, MODEL_DIR, FIG_DIR, METRIC_DIR):
    d.mkdir(parents=True, exist_ok=True)
