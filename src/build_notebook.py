"""Colab notebook'unu (Derin_Ogrenme_Proje.ipynb) hücre hücre üretir."""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
cells = []


def md(s):
    cells.append(("markdown", s.strip("\n")))


def code(s):
    cells.append(("code", s.strip("\n")))


# ---------------------------------------------------------------- 0. Başlık
md(r'''
# YAZ20411 Derin Öğrenme – Dönem Projesi
## DATASET-3: Pirinç Yaprak Hastalıkları Sınıflandırması (Rice Leaf Disease)

**Sınıflar:** Bacterialblight · Blast · Brownspot · Tungro

| Bölüm | İçerik |
|---|---|
| 0 | Kurulum, Drive bağlantısı, ayarlar |
| 1 | Veri yükleme ve keşifsel analiz (EDA) |
| 2 | Kopya (augmented) görüntü tespiti ve **sızıntısız** %70/%10/%20 bölme |
| 3 | Veri hattı (augmentation yalnızca eğitim verisine) |
| 4 | Değerlendirme fonksiyonları (tüm metrikler + grafikler) |
| 5 | Özel CNN – baseline eğitim ve değerlendirme |
| 6 | Optuna ile hiperparametre optimizasyonu |
| 7 | Optimize edilmiş final CNN |
| 8 | Transfer Learning (EfficientNetB0, ResNet50, MobileNetV2, DenseNet121) |
| 9 | Model karşılaştırması |
| 10 | Grad-CAM ve Gradio kullanıcı uygulaması |

> **Çalıştırma:** `Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU` seçin ve hücreleri sırayla çalıştırın.
> Tüm çıktılar (bölmeler, modeller, grafikler, metrikler) Drive'a kaydedilir; oturum koparsa tekrar çalıştırdığınızda eğitilmiş modeller **yeniden eğitilmeden yüklenir**.
''')

# ---------------------------------------------------------------- 0. Kurulum
md(r'''
## 0. Kurulum ve Ayarlar
''')

code(r'''
!pip -q install optuna gradio
!nvidia-smi --query-gpu=name,memory.total --format=csv
''')

code(r'''
import os, json, time, shutil, zipfile, random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import tensorflow as tf
import keras
from keras import layers

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, matthews_corrcoef,
                             precision_score, recall_score, f1_score, confusion_matrix,
                             classification_report, roc_curve, roc_auc_score, auc)
from sklearn.preprocessing import label_binarize

print("TensorFlow:", tf.__version__, "| Keras:", keras.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))

from google.colab import drive
drive.mount("/content/drive")
''')

code(r'''
# ======================= AYARLAR (gerekirse yalnızca burayı değiştirin) =======================
DRIVE_BASE  = Path("/content/drive/MyDrive/DerinOgrenme")
# Veri: Drive'a zip ("Rice Leaf Disease.zip") ya da klasör ("Rice Leaf Disease") olarak yükleyin.
DRIVE_DATA  = DRIVE_BASE / "Rice Leaf Disease.zip"
PROJECT_DIR = DRIVE_BASE / "proje_cikti"          # tüm çıktılar buraya kaydedilir
LOCAL_DATA  = Path("/content/data")              # hızlı okuma için veri yerel diske kopyalanır

CLASS_NAMES = ["Bacterialblight", "Blast", "Brownspot", "Tungro"]
NUM_CLASSES = len(CLASS_NAMES)
SEED = 42

CNN_IMG_SIZE = 128   # özel CNN: hızlı eğitim, HPO maliyeti düşük; lezyonlar bu çözünürlükte korunuyor
TL_IMG_SIZE  = 224   # transfer learning: modeller ImageNet üzerinde 224x224 ile ön-eğitildi

SKIP_IF_EXISTS = True   # Drive'da eğitilmiş model varsa yeniden eğitmek yerine yükle
# ===========================================================================================

SPLIT_DIR  = PROJECT_DIR / "splits"
MODEL_DIR  = PROJECT_DIR / "models"
FIG_DIR    = PROJECT_DIR / "figures"
METRIC_DIR = PROJECT_DIR / "metrics"
for d in (SPLIT_DIR, MODEL_DIR, FIG_DIR, METRIC_DIR):
    d.mkdir(parents=True, exist_ok=True)

keras.utils.set_random_seed(SEED)   # python, numpy ve tensorflow tohumları
AUTOTUNE = tf.data.AUTOTUNE
plt.rcParams["figure.dpi"] = 110

def savefig(name):
    plt.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight", dpi=150)
''')

# ---------------------------------------------------------------- 1. Veri / EDA
md(r'''
## 1. Veri Yükleme ve Keşifsel Veri Analizi (EDA)
Veri Drive'dan Colab'ın yerel diskine kopyalanır (Drive üzerinden doğrudan okumak çok yavaştır).
''')

code(r'''
def find_data_root(base: Path):
    """İçinde 4 sınıf klasörünün bulunduğu dizini bulur."""
    if not base.exists():
        return None
    for d in [base, *[p for p in base.rglob("*") if p.is_dir()]]:
        if all((d / c).is_dir() for c in CLASS_NAMES):
            return d
    return None

def prepare_data():
    root = find_data_root(LOCAL_DATA)
    if root:
        return root
    LOCAL_DATA.mkdir(parents=True, exist_ok=True)
    src = DRIVE_DATA
    if not src.exists():                                   # zip yoksa klasör dene
        alt = DRIVE_BASE / "Rice Leaf Disease"
        assert alt.exists(), f"Veri bulunamadı: {DRIVE_DATA} veya {alt}"
        src = alt
    print("Kopyalanıyor:", src)
    if src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src) as z:
            z.extractall(LOCAL_DATA)
    else:
        shutil.copytree(src, LOCAL_DATA / src.name, dirs_exist_ok=True)
    return find_data_root(LOCAL_DATA)

DATA_ROOT = prepare_data()
print("Veri dizini:", DATA_ROOT)

rows = []
for label, cls in enumerate(CLASS_NAMES):
    for p in sorted((DATA_ROOT / cls).iterdir()):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            rows.append({"path": f"{cls}/{p.name}", "class_name": cls, "label": label})
df_all = pd.DataFrame(rows)
print("Toplam görüntü:", len(df_all))
df_all.class_name.value_counts().reindex(CLASS_NAMES)
''')

code(r'''
# Sınıf dağılımı
counts = df_all.class_name.value_counts().reindex(CLASS_NAMES)
plt.figure(figsize=(7, 4))
ax = sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette="viridis", legend=False)
for i, v in enumerate(counts.values):
    ax.text(i, v + 15, str(v), ha="center")
plt.title("Sınıf Dağılımı"); plt.ylabel("Görüntü sayısı"); plt.xlabel("")
savefig("eda_class_distribution"); plt.show()

# Görüntü boyutları
sizes = pd.Series([Image.open(DATA_ROOT / p).size for p in df_all.path]).value_counts()
print("Görüntü boyutları (genişlik, yükseklik):\n", sizes.head())

# Örnek görüntüler
fig, axes = plt.subplots(4, 6, figsize=(13, 9))
for r, cls in enumerate(CLASS_NAMES):
    sample = df_all[df_all.class_name == cls].sample(6, random_state=SEED)
    for c, p in enumerate(sample.path):
        axes[r, c].imshow(Image.open(DATA_ROOT / p)); axes[r, c].axis("off")
    axes[r, 0].set_title(cls, loc="left", fontsize=11)
plt.suptitle("Sınıflara göre örnek görüntüler"); plt.tight_layout()
savefig("eda_samples"); plt.show()
''')

# ---------------------------------------------------------------- 2. Gruplama ve bölme
md(r'''
## 2. Kopya Görüntü Tespiti ve Sızıntısız Veri Bölme

**Problem:** Veri seti *zaten artırılmış* durumdadır. Aynı orijinal fotoğrafın 90°/180°/270° döndürülmüş ve
yansıtılmış kopyaları farklı dosya adlarıyla bulunmaktadır (ör. `BLAST1_001` ≈ `BLAST2_001` ≈ `BLAST9_001`).
Rastgele bölme yapılırsa aynı yaprak hem eğitim hem test kümesinde yer alır; bu, proje dokümanındaki
*"aynı orijinal görüntüden üretilmiş artırılmış görüntüler eğitim ve test arasında bulunamaz"* kuralını ihlal eder
ve gerçek dışı yüksek doğruluk üretir.

**Çözüm (dosya adlarına güvenmeden, görsel içerikle):**
1. Her görüntü 16×16 gri tonlamalıya küçültülür ve z-normalize edilir.
2. Her görüntünün 8 dihedral varyantı (4 döndürme × yansıma) üretilir.
3. Aynı sınıf içinde, herhangi bir varyantla **korelasyonu > 0.95** olan görüntüler aynı **gruba** bağlanır (Union-Find).
4. Gruplar `StratifiedGroupKFold` ile bölünür → sınıf oranları korunur, bir grup yalnızca tek bir alt kümede bulunur.
5. Bağımsız kontrol: test ile eğitim görüntüleri arasındaki en yüksek benzerlik raporlanır.

> **Neden dosya adına göre değil?** İnceleme sonucunda dosya numaralarının güvenilir olmadığı görüldü:
> `BROWNSPOT1_001` ile `BROWNSPOT1_200`, `BACTERIALBLIGHT_025/_097/_193` aynı fotoğraftır; `TUNGRO1_257…269`
> ardışık çekilmiş neredeyse özdeş karelerdir. ~5900 görüntü aslında yalnızca **~336 farklı sahneden** oluşmaktadır.
> Bu nedenle test başarımı rastgele bölmeye göre daha düşük ama **gerçekçi** olacaktır.
''')

code(r'''
THUMB, CORR_THRESHOLD = 16, 0.95

def thumb(path):
    a = np.asarray(Image.open(path).convert("L").resize((THUMB, THUMB), Image.BILINEAR), dtype=np.float32)
    return (a - a.mean()) / (a.std() + 1e-6)

def d4_variants(a):
    out = []
    for k in range(4):
        r = np.rot90(a, k)
        out += [r, r[:, ::-1]]
    return np.stack([v.ravel() for v in out])          # (8, 256)

class UnionFind:
    def __init__(self, n): self.p = list(range(n))
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb: self.p[rb] = ra

thumb_cache = SPLIT_DIR / "thumbs.npy"
if thumb_cache.exists() and len(np.load(thumb_cache)) == len(df_all):
    THUMBS = np.load(thumb_cache)
else:
    THUMBS = np.stack([thumb(DATA_ROOT / p).ravel() for p in df_all.path])
    np.save(thumb_cache, THUMBS)
VARIANTS = np.stack([d4_variants(t.reshape(THUMB, THUMB)) for t in THUMBS])   # (N, 8, 256)

df_all["group"] = -1
next_gid = 0
for cls in CLASS_NAMES:
    idx = df_all.index[df_all.class_name == cls].to_numpy()
    corr = np.einsum("id,jkd->ijk", THUMBS[idx], VARIANTS[idx]) / (THUMB * THUMB)
    best = corr.max(axis=2); np.fill_diagonal(best, 0)
    uf = UnionFind(len(idx))
    for a, b in zip(*np.where(np.triu(best, 1) > CORR_THRESHOLD)):
        uf.union(a, b)
    roots = {}
    for k in range(len(idx)):
        r = uf.find(k)
        if r not in roots:
            roots[r] = next_gid; next_gid += 1
        df_all.at[idx[k], "group"] = roots[r]

gsize = df_all.groupby("group").size()
summary = df_all.groupby("class_name").agg(goruntu=("path", "size"), benzersiz_grup=("group", "nunique"))
summary["ort_grup_boyutu"] = (summary.goruntu / summary.benzersiz_grup).round(2)
print(summary.reindex(CLASS_NAMES))
print("\nGrup boyutu dağılımı:\n", gsize.value_counts().sort_index())
''')

code(r'''
# Kanıt: aynı gruptaki (aynı orijinal fotoğraftan türetilmiş) görüntüler
fig, axes = plt.subplots(len(CLASS_NAMES), 9, figsize=(16, 7.5))
for r, cls in enumerate(CLASS_NAMES):
    g = df_all[df_all.class_name == cls].groupby("group").size().idxmax()
    members = df_all[df_all.group == g].path.tolist()[:9]
    for c in range(9):
        axes[r, c].axis("off")
        if c < len(members):
            axes[r, c].imshow(Image.open(DATA_ROOT / members[c]))
            axes[r, c].set_title(Path(members[c]).name, fontsize=7)
plt.suptitle("Her satır: aynı orijinal fotoğrafın veri setindeki kopyaları (tek bir grup)")
plt.tight_layout(); savefig("duplicate_groups"); plt.show()
''')

code(r'''
split_files = {s: SPLIT_DIR / f"{s}.csv" for s in ("train", "val", "test")}

if all(f.exists() for f in split_files.values()):
    SPLITS = {s: pd.read_csv(f) for s, f in split_files.items()}
    print("Mevcut bölmeler Drive'dan yüklendi (tüm oturumlarda aynı bölme kullanılır).")
else:
    df = df_all.copy()
    # 1) Test: 5 katın 1'i = %20
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    trval_idx, test_idx = next(sgkf.split(df, df.label, df.group))
    df.loc[df.index[test_idx], "split"] = "test"
    trval = df.iloc[trval_idx]
    # 2) Validation: kalan %80'in 1/8'i = toplamın %10'u
    sgkf2 = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=SEED)
    tr_idx, val_idx = next(sgkf2.split(trval, trval.label, trval.group))
    df.loc[trval.index[val_idx], "split"] = "val"
    df.loc[trval.index[tr_idx], "split"] = "train"
    SPLITS = {s: df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    for s, f in split_files.items():
        SPLITS[s].to_csv(f, index=False)

# --- Dağılım tablosu
tab = pd.DataFrame({s: SPLITS[s].class_name.value_counts() for s in SPLITS}).reindex(CLASS_NAMES)
tab.loc["TOPLAM"] = tab.sum()
pct = (tab.div(tab.sum(axis=1), axis=0) * 100).round(1)
print("Görüntü sayıları:\n", tab, "\n\nSatır bazında oranlar (%):\n", pct)

# --- Sızıntı kontrolü 1: ortak grup
G = {s: set(SPLITS[s].group) for s in SPLITS}
leak = {"train∩val": len(G["train"] & G["val"]), "train∩test": len(G["train"] & G["test"]),
        "val∩test": len(G["val"] & G["test"])}
print("\nOrtak grup sayıları:", leak)
assert all(v == 0 for v in leak.values()), "SIZINTI VAR!"

# --- Sızıntı kontrolü 2: test görüntülerinin eğitimdeki en benzer görüntüye korelasyonu (8 varyant dahil)
pos = {p: i for i, p in enumerate(df_all.path)}
max_corr = []
for cls in CLASS_NAMES:
    te = [pos[p] for p in SPLITS["test"].path[SPLITS["test"].class_name == cls]]
    tr = [pos[p] for p in SPLITS["train"].path[SPLITS["train"].class_name == cls]]
    c = np.einsum("id,jkd->ijk", THUMBS[te], VARIANTS[tr]) / (THUMB * THUMB)
    max_corr.append(c.max(axis=(1, 2)))
max_corr = np.concatenate(max_corr)
print(f"Test→Train en yüksek benzerlik: maks={max_corr.max():.3f}, ort={max_corr.mean():.3f} "
      f"(eşik {CORR_THRESHOLD}; eşik üstü test görüntüsü: {(max_corr > CORR_THRESHOLD).sum()})")

json.dump({"counts": tab.to_dict(), "ratios_percent": pct.to_dict(), "common_groups": leak,
           "test_train_max_corr": float(max_corr.max()), "corr_threshold": CORR_THRESHOLD, "seed": SEED},
          open(METRIC_DIR / "split_summary.json", "w"), indent=2, ensure_ascii=False)

ax = tab.drop("TOPLAM").plot(kind="bar", figsize=(8, 4), rot=0, color=["#4c72b0", "#dd8452", "#55a868"])
plt.title("Train / Validation / Test sınıf dağılımı (stratified, grup bazlı)"); plt.ylabel("Görüntü")
savefig("split_distribution"); plt.show()
''')

# ---------------------------------------------------------------- 3. Veri hattı
md(r'''
## 3. Veri Hattı (tf.data)
- Görüntüler bir kez okunup hedef boyuta getirilir ve bellekte `uint8` olarak tutulur.
- **Data augmentation yalnızca eğitim verisine** uygulanır: rastgele yatay/dikey çevirme, döndürme, yakınlaştırma, kontrast ve parlaklık.
- **Validation ve Test** görüntülerine rastgele dönüşüm uygulanmaz; yalnızca yeniden boyutlandırma ve modelin normalizasyonu yapılır.
- Normalizasyon: özel CNN için `x/255`, transfer learning modelleri için her modelin kendi `preprocess_input` fonksiyonu.
''')

code(r'''
def load_image(path, size):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, (size, size), antialias=True)
    return tf.cast(tf.clip_by_value(tf.round(img), 0, 255), tf.uint8)

_ARRAYS = {}
def get_arrays(split, size):
    """(X uint8, y int) — her (split, boyut) için bir kez okunur, bellekte tutulur."""
    key = (split, size)
    if key not in _ARRAYS:
        df = SPLITS[split]
        paths = [str(DATA_ROOT / p) for p in df.path]
        ds = tf.data.Dataset.from_tensor_slices(paths).map(lambda p: load_image(p, size),
                                                            num_parallel_calls=AUTOTUNE).batch(256)
        _ARRAYS[key] = (np.concatenate([b.numpy() for b in ds]), df.label.to_numpy())
    return _ARRAYS[key]

augmenter = keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.15, fill_mode="reflect"),
    layers.RandomZoom((-0.15, 0.15), fill_mode="reflect"),
    layers.RandomContrast(0.2),
    layers.RandomBrightness(0.15, value_range=(0, 255)),
], name="augmenter")

def cnn_preprocess(x):
    return x / 255.0

def make_ds(split, size, batch_size, preprocess, training=False):
    X, y = get_arrays(split, size)
    ds = tf.data.Dataset.from_tensor_slices((X, keras.utils.to_categorical(y, NUM_CLASSES)))
    if training:
        ds = ds.shuffle(len(X), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).map(lambda x, t: (tf.cast(x, tf.float32), t), num_parallel_calls=AUTOTUNE)
    if training:                                   # augmentation SADECE eğitimde
        ds = ds.map(lambda x, t: (augmenter(x, training=True), t))
    ds = ds.map(lambda x, t: (preprocess(x), t), num_parallel_calls=AUTOTUNE)
    return ds.prefetch(AUTOTUNE)

for s in ("train", "val", "test"):
    X, y = get_arrays(s, CNN_IMG_SIZE)
    print(f"{s:5s}: X={X.shape}, y={np.bincount(y)}")
''')

code(r'''
# Augmentation örneği: aynı eğitim görüntüsünün 7 farklı rastgele artırılmış hali
X, y = get_arrays("train", CNN_IMG_SIZE)
fig, axes = plt.subplots(3, 8, figsize=(15, 6))
for r, i in enumerate(np.random.RandomState(SEED).choice(len(X), 3, replace=False)):
    axes[r, 0].imshow(X[i]); axes[r, 0].set_title(f"Orijinal\n{CLASS_NAMES[y[i]]}", fontsize=8)
    batch = tf.repeat(tf.cast(X[i:i + 1], tf.float32), 7, axis=0)
    aug = augmenter(batch, training=True).numpy()
    for c in range(7):
        axes[r, c + 1].imshow(np.clip(aug[c], 0, 255).astype("uint8"))
    for a in axes[r]: a.axis("off")
plt.suptitle("Eğitim verisine uygulanan data augmentation örnekleri"); plt.tight_layout()
savefig("augmentation_examples"); plt.show()
''')

# ---------------------------------------------------------------- 4. Değerlendirme
md(r'''
## 4. Eğitim ve Değerlendirme Yardımcı Fonksiyonları
- **Callback'ler:** `EarlyStopping` (val_loss, en iyi ağırlıklar geri yüklenir), `ModelCheckpoint` (en iyi model Drive'a kaydedilir), `ReduceLROnPlateau`, `CSVLogger`.
- **Test metrikleri:** Accuracy, Balanced Accuracy, MCC, Precision, Recall, F1 (macro ve weighted), ROC AUC (One-vs-Rest).
- **Görseller:** Accuracy/Loss eğrileri, Confusion Matrix (sayı + normalize), Classification Report, ROC eğrileri.
''')

code(r'''
def train_model(model, name, size, preprocess, batch_size, epochs, patience=8, initial_epoch=0):
    """Modeli eğitir; en iyi ağırlıkları Drive'a kaydeder. Model zaten varsa yükler."""
    ckpt, hist_path = MODEL_DIR / f"{name}.keras", METRIC_DIR / f"{name}_history.json"
    if SKIP_IF_EXISTS and ckpt.exists() and hist_path.exists():
        print(f"[{name}] Drive'da bulundu → yükleniyor (yeniden eğitilmiyor).")
        return keras.models.load_model(str(ckpt)), json.load(open(hist_path))

    train_ds = make_ds("train", size, batch_size, preprocess, training=True)
    val_ds = make_ds("val", size, batch_size, preprocess)
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True, verbose=1),
        keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True, verbose=0),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=max(2, patience // 3),
                                          min_lr=1e-7, verbose=1),
        keras.callbacks.CSVLogger(str(METRIC_DIR / f"{name}_log.csv")),
    ]
    t0 = time.time()
    h = model.fit(train_ds, validation_data=val_ds, epochs=epochs, initial_epoch=initial_epoch,
                  callbacks=callbacks, verbose=2)
    history = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    history["train_time_sec"] = time.time() - t0
    json.dump(history, open(hist_path, "w"), indent=2)
    return keras.models.load_model(str(ckpt)), history


def plot_history(history, name):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ep = range(1, len(history["loss"]) + 1)
    ax[0].plot(ep, history["accuracy"], label="Train Accuracy")
    ax[0].plot(ep, history["val_accuracy"], label="Validation Accuracy")
    ax[0].set_title(f"{name} – Accuracy"); ax[0].set_xlabel("Epoch"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ep, history["loss"], label="Train Loss")
    ax[1].plot(ep, history["val_loss"], label="Validation Loss")
    best = int(np.argmin(history["val_loss"]))
    ax[1].axvline(best + 1, ls="--", c="gray", label=f"En iyi epoch ({best + 1})")
    ax[1].set_title(f"{name} – Loss"); ax[1].set_xlabel("Epoch"); ax[1].legend(); ax[1].grid(alpha=.3)
    plt.tight_layout(); savefig(f"{name}_history"); plt.show()


def predict_proba(model, split, size, preprocess, batch_size=64):
    X, y = get_arrays(split, size)
    ds = (tf.data.Dataset.from_tensor_slices(X).batch(batch_size)
          .map(lambda x: preprocess(tf.cast(x, tf.float32))).prefetch(AUTOTUNE))
    return model.predict(ds, verbose=0), y


def evaluate_model(model, name, size, preprocess, history=None):
    res = {"model": name, "params": int(model.count_params()), "input_size": size}
    # Train / Validation / Test accuracy (augmentation'sız, temiz veri üzerinde)
    for s in ("train", "val", "test"):
        p, y = predict_proba(model, s, size, preprocess)
        res[f"{s}_accuracy"] = float(accuracy_score(y, p.argmax(1)))
        if s == "val":
            res["val_loss"] = float(keras.losses.categorical_crossentropy(
                keras.utils.to_categorical(y, NUM_CLASSES), p).numpy().mean())
    probs, y_true = p, y                      # son döngü = test
    y_pred = probs.argmax(1)

    # Çıkarım süresi (görüntü başına)
    X_test, _ = get_arrays("test", size)
    t0 = time.time(); predict_proba(model, "test", size, preprocess)
    res["inference_ms_per_image"] = (time.time() - t0) / len(X_test) * 1000

    res.update({
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro"),
        "recall_macro": recall_score(y_true, y_pred, average="macro"),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted"),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "roc_auc_macro_ovr": roc_auc_score(y_true, probs, multi_class="ovr", average="macro"),
    })
    if history is not None:
        res["epochs_trained"] = len(history["loss"])
        res["train_time_sec"] = history.get("train_time_sec")
    res = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in res.items()}

    print(f"\n{'=' * 60}\n{name} – SONUÇLAR\n{'=' * 60}")
    print(f"Train Acc: {res['train_accuracy']:.4f} | Val Acc: {res['val_accuracy']:.4f} | Test Acc: {res['test_accuracy']:.4f}")
    print(pd.Series({k: res[k] for k in ["accuracy", "balanced_accuracy", "mcc", "precision_macro",
                                          "recall_macro", "f1_macro", "roc_auc_macro_ovr"]}).round(4).to_string())

    # Classification report
    rep = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)
    print("\nClassification Report (Test):\n", rep)
    (METRIC_DIR / f"{name}_classification_report.txt").write_text(rep)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax[0])
    ax[0].set_title(f"{name} – Confusion Matrix"); ax[0].set_xlabel("Tahmin"); ax[0].set_ylabel("Gerçek")
    sns.heatmap(cm / cm.sum(1, keepdims=True), annot=True, fmt=".2%", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax[1])
    ax[1].set_title("Normalize (satır bazında)"); ax[1].set_xlabel("Tahmin"); ax[1].set_ylabel("Gerçek")
    plt.tight_layout(); savefig(f"{name}_confusion_matrix"); plt.show()

    # ROC eğrileri (One-vs-Rest)
    Yb = label_binarize(y_true, classes=range(NUM_CLASSES))
    plt.figure(figsize=(7, 6))
    fprs, tprs = [], []
    for i, cls in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(Yb[:, i], probs[:, i]); fprs.append(fpr); tprs.append(tpr)
        plt.plot(fpr, tpr, label=f"{cls} (AUC={auc(fpr, tpr):.4f})")
    fpr_m, tpr_m, _ = roc_curve(Yb.ravel(), probs.ravel())
    plt.plot(fpr_m, tpr_m, "k--", label=f"Micro-avg (AUC={auc(fpr_m, tpr_m):.4f})")
    grid = np.unique(np.concatenate(fprs))
    mean_tpr = np.mean([np.interp(grid, f, t) for f, t in zip(fprs, tprs)], axis=0)
    plt.plot(grid, mean_tpr, "k:", label=f"Macro-avg (AUC={auc(grid, mean_tpr):.4f})")
    plt.plot([0, 1], [0, 1], c="lightgray")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"{name} – ROC Curve (ROC AUC macro = {res['roc_auc_macro_ovr']:.4f})")
    plt.legend(loc="lower right"); plt.grid(alpha=.3)
    savefig(f"{name}_roc"); plt.show()

    np.save(METRIC_DIR / f"{name}_test_probs.npy", probs)
    json.dump(res, open(METRIC_DIR / f"{name}_metrics.json", "w"), indent=2)
    return res
''')

# ---------------------------------------------------------------- 5. CNN baseline
md(r'''
## 5. Özel CNN Mimarisi

Her blok: **Conv2D → BatchNorm → ReLU → Conv2D → BatchNorm → ReLU → MaxPooling → Dropout**.
Bloklardan sonra **Global Average Pooling → Dense (ReLU) → Dropout → Dense (Softmax)**.

- Filtre sayısı her blokta iki katına çıkar (ör. 32 → 64 → 128 → 256).
- `Global Average Pooling`, `Flatten`'a göre çok daha az parametre üretir → aşırı öğrenme riski azalır.
- Weight decay, L2 düzenlileştirme (`kernel_regularizer`) olarak uygulanır.
- **Loss:** `categorical_crossentropy` (çok sınıflı, one-hot etiketler, softmax çıkışı).
- **Baseline:** Adam, lr=1e-3, batch=32, en fazla 50 epoch (EarlyStopping ile erken durur).
''')

code(r'''
def make_optimizer(name, lr):
    return {"adam": lambda: keras.optimizers.Adam(lr),
            "sgd": lambda: keras.optimizers.SGD(lr, momentum=0.9, nesterov=True),
            "rmsprop": lambda: keras.optimizers.RMSprop(lr)}[name]()

def build_cnn(filters=32, kernel_size=3, n_blocks=4, dropout=0.3, dense_units=128,
              weight_decay=1e-4, optimizer="adam", lr=1e-3, input_size=CNN_IMG_SIZE, name="custom_cnn"):
    reg = keras.regularizers.l2(weight_decay) if weight_decay > 0 else None
    inp = keras.Input((input_size, input_size, 3), name="input")
    x = inp
    for b in range(n_blocks):
        f = min(filters * 2 ** b, 512)
        for c in range(2):
            x = layers.Conv2D(f, kernel_size, padding="same", use_bias=False,
                              kernel_regularizer=reg, name=f"block{b + 1}_conv{c + 1}")(x)
            x = layers.BatchNormalization(name=f"block{b + 1}_bn{c + 1}")(x)
            x = layers.Activation("relu", name=f"block{b + 1}_relu{c + 1}")(x)
        x = layers.MaxPooling2D(name=f"block{b + 1}_pool")(x)
        x = layers.Dropout(dropout / 2, name=f"block{b + 1}_drop")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(dense_units, activation="relu", kernel_regularizer=reg, name="fc")(x)
    x = layers.Dropout(dropout, name="fc_drop")(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax", name="output")(x)
    model = keras.Model(inp, out, name=name)
    model.compile(optimizer=make_optimizer(optimizer, lr), loss="categorical_crossentropy", metrics=["accuracy"])
    return model

baseline = build_cnn()
baseline.summary()
''')

code(r'''
keras.backend.clear_session(); keras.utils.set_random_seed(SEED)
baseline, hist_baseline = train_model(build_cnn(), "cnn_baseline", CNN_IMG_SIZE, cnn_preprocess,
                                      batch_size=32, epochs=50, patience=8)
plot_history(hist_baseline, "cnn_baseline")
''')

code(r'''
res_baseline = evaluate_model(baseline, "cnn_baseline", CNN_IMG_SIZE, cnn_preprocess, hist_baseline)
''')

# ---------------------------------------------------------------- 6. Optuna
md(r'''
## 6. Hiperparametre Optimizasyonu (Optuna – TPE + Median Pruner)

| Hiperparametre | Arama uzayı |
|---|---|
| Learning Rate | 1e-4 – 1e-2 (log) |
| Batch Size | 16, 32, 64 |
| Optimizer | Adam, SGD, RMSprop |
| Dropout Rate | 0.2 – 0.5 |
| Number of Filters (ilk blok) | 16, 32, 64 |
| Kernel Size | 3×3, 5×5 |
| Dense Layer Neurons | 64, 128, 256 |
| Weight Decay (L2) | 1e-5 – 1e-3 (log) |
| Blok sayısı | 3, 4 |

- **Amaç fonksiyonu:** en yüksek **validation accuracy**. Test seti bu aşamada **hiç kullanılmaz**.
- Kötü giden denemeler `MedianPruner` ile erken kesilir.
- Çalışma `optuna.db` dosyasında Drive'a kaydedilir; oturum koparsa kalan denemelerden devam eder.
''')

code(r'''
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

N_TRIALS   = 30    # T4 GPU'da yaklaşık 1–1.5 saat
HPO_EPOCHS = 25

class PruningCallback(keras.callbacks.Callback):
    def __init__(self, trial):
        super().__init__(); self.trial, self.pruned = trial, False
    def on_epoch_end(self, epoch, logs=None):
        self.trial.report(logs["val_accuracy"], epoch)
        if self.trial.should_prune():
            self.pruned = True; self.model.stop_training = True

def objective(trial):
    keras.backend.clear_session(); keras.utils.set_random_seed(SEED)
    params = dict(
        lr=trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        optimizer=trial.suggest_categorical("optimizer", ["adam", "sgd", "rmsprop"]),
        dropout=trial.suggest_float("dropout", 0.2, 0.5, step=0.05),
        filters=trial.suggest_categorical("filters", [16, 32, 64]),
        kernel_size=trial.suggest_categorical("kernel_size", [3, 5]),
        dense_units=trial.suggest_categorical("dense_units", [64, 128, 256]),
        weight_decay=trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True),
        n_blocks=trial.suggest_categorical("n_blocks", [3, 4]),
    )
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    model = build_cnn(**params)
    pruner_cb = PruningCallback(trial)
    h = model.fit(make_ds("train", CNN_IMG_SIZE, batch_size, cnn_preprocess, training=True),
                  validation_data=make_ds("val", CNN_IMG_SIZE, batch_size, cnn_preprocess),
                  epochs=HPO_EPOCHS, verbose=0,
                  callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                                           restore_best_weights=True), pruner_cb])
    trial.set_user_attr("epochs", len(h.history["loss"]))
    trial.set_user_attr("best_val_loss", float(min(h.history["val_loss"])))
    if pruner_cb.pruned:
        raise optuna.TrialPruned()
    return float(max(h.history["val_accuracy"]))

LOCAL_DB, DRIVE_DB = Path("/content/optuna.db"), PROJECT_DIR / "optuna.db"
if DRIVE_DB.exists() and not LOCAL_DB.exists():
    shutil.copy(DRIVE_DB, LOCAL_DB)

study = optuna.create_study(study_name="rice_cnn", direction="maximize", storage=f"sqlite:///{LOCAL_DB}",
                            load_if_exists=True, sampler=TPESampler(seed=SEED),
                            pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=5))

def backup(study, trial):
    shutil.copy(LOCAL_DB, DRIVE_DB)
    print(f"Deneme {trial.number:2d} | {trial.state.name:8s} | değer={trial.value} | {trial.params}")

done = len([t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)])
remaining = max(0, N_TRIALS - done)
print(f"Tamamlanan deneme: {done}, kalan: {remaining}")
if remaining:
    study.optimize(objective, n_trials=remaining, callbacks=[backup], gc_after_trial=True)

print("\nEn iyi validation accuracy:", study.best_value)
print("En iyi hiperparametreler:", study.best_params)
json.dump({"best_val_accuracy": study.best_value, "best_params": study.best_params},
          open(METRIC_DIR / "optuna_best.json", "w"), indent=2)
study.trials_dataframe().to_csv(METRIC_DIR / "optuna_trials.csv", index=False)
''')

code(r'''
from optuna.visualization import matplotlib as ovis
import warnings; warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

ovis.plot_optimization_history(study); plt.gcf().set_size_inches(9, 4.5)
savefig("optuna_history"); plt.show()
ovis.plot_param_importances(study); plt.gcf().set_size_inches(8, 4.5)
savefig("optuna_param_importance"); plt.show()
ovis.plot_slice(study, params=["lr", "batch_size", "optimizer", "dropout", "filters", "dense_units"])
plt.gcf().set_size_inches(18, 4); savefig("optuna_slice"); plt.show()

df_trials = study.trials_dataframe()
df_trials[df_trials.state == "COMPLETE"].sort_values("value", ascending=False).head(10)
''')

# ---------------------------------------------------------------- 7. Final CNN
md(r'''
## 7. Optimize Edilmiş Final CNN
En iyi hiperparametrelerle model daha uzun süre (en fazla 80 epoch, patience=10) eğitilir ve **test seti ilk kez** burada kullanılır.
''')

code(r'''
best = dict(study.best_params)
best_bs = best.pop("batch_size")
print("Final CNN parametreleri:", best, "| batch_size:", best_bs)

keras.backend.clear_session(); keras.utils.set_random_seed(SEED)
cnn_opt = build_cnn(**best, name="custom_cnn_optimized")
cnn_opt.summary()
cnn_opt, hist_cnn_opt = train_model(cnn_opt, "cnn_optimized", CNN_IMG_SIZE, cnn_preprocess,
                                    batch_size=best_bs, epochs=80, patience=10)
plot_history(hist_cnn_opt, "cnn_optimized")
''')

code(r'''
res_cnn_opt = evaluate_model(cnn_opt, "cnn_optimized", CNN_IMG_SIZE, cnn_preprocess, hist_cnn_opt)
''')

# ---------------------------------------------------------------- 8. Transfer learning
md(r'''
## 8. Transfer Learning
[keras.io/api/applications](https://keras.io/api/applications/) modellerinden 4 farklı mimari ailesi seçildi:

| Model | Neden |
|---|---|
| **EfficientNetB0** | Bileşik ölçekleme, düşük parametreyle yüksek doğruluk |
| **ResNet50** | Residual bağlantılar, klasik güçlü referans |
| **MobileNetV2** | Mobil/gerçek zamanlı uygulama için hafif |
| **DenseNet121** | Yoğun bağlantılar, özelliklerin yeniden kullanımı |

**Strateji (optimizasyon yapılmadan, tüm modellere aynı ayarlar):**
1. ImageNet ağırlıkları yüklenir, gövde **dondurulur**; üzerine GAP → Dropout(0.3) → Dense(softmax) eklenir. Adam(1e-3), en fazla 15 epoch.
2. *(İsteğe bağlı, `FINE_TUNE=True`)* Gövdenin son 30 katmanı (BatchNorm hariç) çözülür ve Adam(1e-5) ile en fazla 15 epoch daha ince ayar yapılır.
''')

code(r'''
TL_MODELS = {
    "EfficientNetB0": (keras.applications.EfficientNetB0, keras.applications.efficientnet.preprocess_input),
    "ResNet50":       (keras.applications.ResNet50,       keras.applications.resnet.preprocess_input),
    "MobileNetV2":    (keras.applications.MobileNetV2,    keras.applications.mobilenet_v2.preprocess_input),
    "DenseNet121":    (keras.applications.DenseNet121,    keras.applications.densenet.preprocess_input),
}
PREPROCESS = {"cnn_baseline": cnn_preprocess, "cnn_optimized": cnn_preprocess,
              **{f"tl_{k}": v[1] for k, v in TL_MODELS.items()}}
FINE_TUNE, FT_LAYERS, TL_BATCH = True, 30, 32

def build_tl(name, size=TL_IMG_SIZE):
    App, _ = TL_MODELS[name]
    inp = keras.Input((size, size, 3), name="input")
    base = App(include_top=False, weights="imagenet", input_tensor=inp)   # düz (flat) graf → Grad-CAM kolay
    for l in base.layers:
        l.trainable = False
    x = layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = layers.Dropout(0.3, name="head_drop")(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax", name="output")(x)
    model = keras.Model(inp, out, name=f"tl_{name}")
    model.compile(keras.optimizers.Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
    return model

def train_tl(name):
    tag, pre = f"tl_{name}", TL_MODELS[name][1]
    keras.backend.clear_session(); keras.utils.set_random_seed(SEED)
    # Aşama 1: dondurulmuş gövde
    model, h1 = train_model(build_tl(name), f"{tag}_stage1", TL_IMG_SIZE, pre, TL_BATCH, epochs=15, patience=5)
    if not FINE_TUNE:
        return model, h1
    # Aşama 2: ince ayar
    final_ckpt = MODEL_DIR / f"{tag}.keras"
    if not (SKIP_IF_EXISTS and final_ckpt.exists()):
        head_start = [l.name for l in model.layers].index("gap")
        base_layers = model.layers[1:head_start]
        for l in base_layers[-FT_LAYERS:]:
            if not isinstance(l, layers.BatchNormalization):
                l.trainable = True
        model.compile(keras.optimizers.Adam(1e-5), loss="categorical_crossentropy", metrics=["accuracy"])
    model, h2 = train_model(model, tag, TL_IMG_SIZE, pre, TL_BATCH, epochs=len(h1["loss"]) + 15,
                            patience=5, initial_epoch=len(h1["loss"]))
    hist = {k: h1[k] + h2[k] for k in ("loss", "val_loss", "accuracy", "val_accuracy")}
    hist["train_time_sec"] = h1.get("train_time_sec", 0) + h2.get("train_time_sec", 0)
    hist["fine_tune_start"] = len(h1["loss"])
    json.dump(hist, open(METRIC_DIR / f"{tag}_merged_history.json", "w"), indent=2)
    return model, hist

TL_RESULTS = {}
''')

for tl in ["EfficientNetB0", "ResNet50", "MobileNetV2", "DenseNet121"]:
    md(f"### 8.{['EfficientNetB0', 'ResNet50', 'MobileNetV2', 'DenseNet121'].index(tl) + 1} {tl}")
    code(f'''
model_tl, hist_tl = train_tl("{tl}")
plot_history(hist_tl, "tl_{tl}")
TL_RESULTS["{tl}"] = evaluate_model(model_tl, "tl_{tl}", TL_IMG_SIZE, TL_MODELS["{tl}"][1], hist_tl)
del model_tl; keras.backend.clear_session()
''')

# ---------------------------------------------------------------- 9. Karşılaştırma
md(r'''
## 9. Model Karşılaştırması
> Uygulamaya aktarılacak model **validation accuracy**'ye göre seçilir (eşitlikte val_loss). Test seti model seçiminde kullanılmaz; yalnızca raporlanır.
''')

code(r'''
names = ["cnn_baseline", "cnn_optimized"] + [f"tl_{k}" for k in TL_MODELS]
cmp = pd.DataFrame([json.load(open(METRIC_DIR / f"{n}_metrics.json")) for n in names]).set_index("model")
cols = ["train_accuracy", "val_accuracy", "test_accuracy", "balanced_accuracy", "mcc", "precision_macro",
        "recall_macro", "f1_macro", "roc_auc_macro_ovr", "params", "inference_ms_per_image",
        "epochs_trained", "train_time_sec"]
cmp = cmp[cols]
cmp.to_csv(METRIC_DIR / "model_comparison.csv")
display(cmp.style.format({c: "{:.4f}" for c in cols[:9]} | {"params": "{:,.0f}", "inference_ms_per_image": "{:.2f}",
                                                         "train_time_sec": "{:.0f}"})
        .background_gradient(subset=cols[:9], cmap="Greens"))

m = ["test_accuracy", "balanced_accuracy", "mcc", "f1_macro", "roc_auc_macro_ovr"]
cmp[m].plot(kind="bar", figsize=(13, 5), rot=15, width=0.8)
plt.ylim(max(0, cmp[m].values.min() - 0.05), 1.0); plt.title("Test seti metrik karşılaştırması")
plt.legend(loc="lower right", ncol=5); plt.grid(axis="y", alpha=.3)
savefig("comparison_metrics"); plt.show()

fig, ax = plt.subplots(figsize=(8, 5))
for n, r in cmp.iterrows():
    ax.scatter(r.params / 1e6, r.test_accuracy, s=120); ax.annotate(n, (r.params / 1e6, r.test_accuracy),
                                                                    textcoords="offset points", xytext=(5, 5))
ax.set_xlabel("Parametre sayısı (milyon)"); ax.set_ylabel("Test accuracy"); ax.grid(alpha=.3)
ax.set_title("Doğruluk – Model boyutu"); savefig("comparison_params_vs_acc"); plt.show()

# Model seçimi (validation'a göre)
vl = {n: json.load(open(METRIC_DIR / f"{n}_metrics.json"))["val_loss"] for n in names}
best_name = max(names, key=lambda n: (round(cmp.loc[n, "val_accuracy"], 4), -vl[n]))
best_info = {"model": best_name,
             "input_size": CNN_IMG_SIZE if best_name.startswith("cnn") else TL_IMG_SIZE,
             "val_accuracy": float(cmp.loc[best_name, "val_accuracy"]),
             "test_accuracy": float(cmp.loc[best_name, "test_accuracy"])}
json.dump(best_info, open(METRIC_DIR / "best_model.json", "w"), indent=2)
print("Uygulama için seçilen model:", best_info)
''')

code(r'''
# Tüm modellerin ROC eğrileri (macro) tek grafikte
plt.figure(figsize=(7, 6))
y_test = SPLITS["test"].label.to_numpy(); Yb = label_binarize(y_test, classes=range(NUM_CLASSES))
for n in names:
    p = np.load(METRIC_DIR / f"{n}_test_probs.npy")
    fpr, tpr, _ = roc_curve(Yb.ravel(), p.ravel())
    plt.plot(fpr, tpr, label=f"{n} (micro AUC={auc(fpr, tpr):.4f})")
plt.plot([0, 1], [0, 1], c="lightgray"); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.grid(alpha=.3)
plt.title("Tüm modeller – ROC (micro-average)"); plt.legend(loc="lower right", fontsize=8)
savefig("comparison_roc"); plt.show()
''')

# ---------------------------------------------------------------- 10. Grad-CAM + Gradio
md(r'''
## 10. Kullanıcı Uygulaması (Grad-CAM + Gradio)
Seçilen en iyi model, kullanıcının yaprak fotoğrafı yükleyip hastalık tahmini aldığı bir web uygulamasına dönüştürülür.
**Grad-CAM** ısı haritası, modelin kararını verirken yaprağın hangi bölgelerine baktığını gösterir (açıklanabilirlik).
''')

code(r'''
import matplotlib.cm as mcm

best_info = json.load(open(METRIC_DIR / "best_model.json"))
APP_NAME, APP_SIZE = best_info["model"], best_info["input_size"]
APP_PRE = PREPROCESS[APP_NAME]
app_model = keras.models.load_model(str(MODEL_DIR / f"{APP_NAME}.keras"))

def last_conv_layer(model):
    for l in reversed(model.layers):
        if len(l.output.shape) == 4:
            return l.name

APP_LAYER = last_conv_layer(app_model)
grad_model = keras.Model(app_model.inputs, [app_model.get_layer(APP_LAYER).output, app_model.output])
print("Model:", APP_NAME, "| Grad-CAM katmanı:", APP_LAYER)

def to_input(img_uint8):
    x = tf.image.resize(img_uint8, (APP_SIZE, APP_SIZE), antialias=True)
    return tf.clip_by_value(tf.round(x), 0, 255)

def gradcam(img_uint8):
    x = APP_PRE(tf.cast(to_input(img_uint8), tf.float32))[None]
    with tf.GradientTape() as tape:
        conv, preds = grad_model(x, training=False)
        cls = int(tf.argmax(preds[0]))
        score = preds[:, cls]
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * weights, axis=-1))
    cam = (cam / (tf.reduce_max(cam) + 1e-8)).numpy()
    return cam, preds[0].numpy()

def overlay(img_uint8, cam, alpha=0.4):
    h, w = img_uint8.shape[:2]
    cam_r = tf.image.resize(cam[..., None], (h, w)).numpy()[..., 0]
    heat = mcm.jet(cam_r)[..., :3] * 255
    return np.clip((1 - alpha) * img_uint8 + alpha * heat, 0, 255).astype("uint8")

# Test setinden örnekler
sample = SPLITS["test"].groupby("class_name").sample(2, random_state=SEED)
fig, axes = plt.subplots(2, len(sample), figsize=(2.3 * len(sample), 5))
for c, (_, r) in enumerate(sample.iterrows()):
    img = np.asarray(Image.open(DATA_ROOT / r.path).convert("RGB"))
    cam, p = gradcam(img)
    axes[0, c].imshow(img); axes[0, c].set_title(f"Gerçek: {r.class_name}", fontsize=8)
    axes[1, c].imshow(overlay(img, cam))
    ok = CLASS_NAMES[p.argmax()] == r.class_name
    axes[1, c].set_title(f"Tahmin: {CLASS_NAMES[p.argmax()]}\n%{p.max() * 100:.1f}", fontsize=8,
                         color="green" if ok else "red")
    axes[0, c].axis("off"); axes[1, c].axis("off")
plt.suptitle(f"Grad-CAM – {APP_NAME}"); plt.tight_layout(); savefig("gradcam_examples"); plt.show()
''')

code(r'''
import gradio as gr

TR_NAMES = {"Bacterialblight": "Bakteriyel Yaprak Yanıklığı", "Blast": "Yanıklık (Blast)",
            "Brownspot": "Kahverengi Leke", "Tungro": "Tungro Virüsü"}

def predict(img):
    if img is None:
        return None, None, ""
    img = np.asarray(img.convert("RGB") if isinstance(img, Image.Image) else img)[..., :3].astype("uint8")
    cam, p = gradcam(img)
    labels = {f"{c} – {TR_NAMES[c]}": float(v) for c, v in zip(CLASS_NAMES, p)}
    top = CLASS_NAMES[int(p.argmax())]
    msg = f"### Tahmin: **{TR_NAMES[top]}** (%{p.max() * 100:.1f} güven)"
    if p.max() < 0.6:
        msg += "\n\n⚠️ Düşük güven: fotoğrafı daha yakından ve net çekmeyi deneyin."
    return labels, overlay(img, cam), msg

examples = [str(DATA_ROOT / p) for p in SPLITS["test"].groupby("class_name").sample(1, random_state=1).path]

with gr.Blocks(title="Pirinç Yaprak Hastalığı Teşhisi") as demo:
    gr.Markdown(f"# 🌾 Pirinç Yaprak Hastalığı Teşhis Sistemi\n"
                f"Bir pirinç yaprağı fotoğrafı yükleyin. Model: **{APP_NAME}** "
                f"(test doğruluğu %{best_info['test_accuracy'] * 100:.2f})")
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="numpy", label="Yaprak fotoğrafı")
            btn = gr.Button("Teşhis et", variant="primary")
            gr.Examples(examples, inputs=inp)
        with gr.Column():
            out_md = gr.Markdown()
            out_lbl = gr.Label(num_top_classes=4, label="Sınıf olasılıkları")
            out_cam = gr.Image(label="Grad-CAM: modelin odaklandığı bölgeler")
    btn.click(predict, inputs=inp, outputs=[out_lbl, out_cam, out_md])
    inp.change(predict, inputs=inp, outputs=[out_lbl, out_cam, out_md])

demo.launch(share=True, debug=False)   # paylaşılabilir genel bağlantı üretir
''')

md(r'''
## 11. Rapor için Özet
Aşağıdaki hücre, raporda kullanılacak tüm sayısal sonuçları tek yerde toplar. Tüm grafikler `proje_cikti/figures`, metrikler `proje_cikti/metrics` klasöründedir.
''')

code(r'''
print("=== VERİ BÖLME ===")
print(json.dumps(json.load(open(METRIC_DIR / "split_summary.json")), indent=1, ensure_ascii=False)[:1500])
print("\n=== OPTUNA EN İYİ ===")
print(json.load(open(METRIC_DIR / "optuna_best.json")))
print("\n=== KARŞILAŞTIRMA ===")
print(pd.read_csv(METRIC_DIR / "model_comparison.csv", index_col=0).round(4).to_markdown())
print("\n=== UYGULAMA MODELİ ===")
print(json.load(open(METRIC_DIR / "best_model.json")))
''')

# ---------------------------------------------------------------- yaz
nb = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {"colab": {"provenance": [], "gpuType": "T4"}, "accelerator": "GPU",
                 "kernelspec": {"name": "python3", "display_name": "Python 3"},
                 "language_info": {"name": "python"}},
    "cells": [],
}
for t, src in cells:
    lines = src.split("\n")
    source = [l + "\n" for l in lines[:-1]] + [lines[-1]]
    c = {"cell_type": t, "metadata": {}, "source": source}
    if t == "code":
        c.update({"execution_count": None, "outputs": []})
    nb["cells"].append(c)
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"{OUT} yazıldı: {len(cells)} hücre")
