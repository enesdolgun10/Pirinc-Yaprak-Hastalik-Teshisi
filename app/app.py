"""
Pirinç Yaprak Hastalığı Teşhis Uygulaması (Gradio + Grad-CAM)
YAZ20411 Derin Öğrenme – Dönem Projesi, DATASET-3

Çalıştırma (proje klasöründen):
    pip install -r app/requirements.txt
    python app/app.py                        # metrics/best_model.json'daki modeli kullanır
    python app/app.py --model cnn_optimized  # başka bir modeli denemek için

Gerekli dosyalar:
    models/<model_adi>.keras   (Drive: DerinOgrenme/proje_cikti/models/)
    metrics/best_model.json    (uygulama modeli ve metrikleri)
"""
import argparse
import html
import json
from pathlib import Path

import numpy as np
import keras
import tensorflow as tf
import gradio as gr
import matplotlib.cm as mcm
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
METRIC_DIR = ROOT / "metrics"
DEMO_DIR = ROOT / "demo_gorselleri"

CLASS_NAMES = ["Bacterialblight", "Blast", "Brownspot", "Tungro"]
TR_NAMES = {
    "Bacterialblight": "Bakteriyel yaprak yanıklığı",
    "Blast": "Yanıklık (Blast)",
    "Brownspot": "Kahverengi leke",
    "Tungro": "Tungro virüsü",
}
DESCRIPTIONS = {
    "Bacterialblight": "Xanthomonas oryzae bakterisinin neden olduğu, yaprak kenarlarından başlayan sarımsı-beyaz kuruma.",
    "Blast": "Magnaporthe oryzae mantarının neden olduğu, ortası gri, kenarı kahverengi iğ şeklinde lekeler.",
    "Brownspot": "Bipolaris oryzae mantarının neden olduğu, yaprak üzerinde dağınık oval kahverengi lekeler.",
    "Tungro": "Yaprak pireleriyle taşınan virüs; yapraklarda sarı-turuncu renk değişimi ve bodurlaşma.",
}
MODEL_LABELS = {
    "cnn_baseline": "Özel CNN (baseline)",
    "cnn_optimized": "Özel CNN (Optuna ile optimize)",
    "tl_EfficientNetB0": "EfficientNetB0",
    "tl_ResNet50": "ResNet50",
    "tl_MobileNetV2": "MobileNetV2",
    "tl_DenseNet121": "DenseNet121",
}

# Notebook'taki ön işleme ile birebir aynı olmalı
PREPROCESS = {
    "cnn_baseline": lambda x: x / 255.0,
    "cnn_optimized": lambda x: x / 255.0,
    "tl_EfficientNetB0": keras.applications.efficientnet.preprocess_input,
    "tl_ResNet50": keras.applications.resnet.preprocess_input,
    "tl_MobileNetV2": keras.applications.mobilenet_v2.preprocess_input,
    "tl_DenseNet121": keras.applications.densenet.preprocess_input,
}
INPUT_SIZE = {"cnn_baseline": 128, "cnn_optimized": 128}  # diğerleri 224
LOW_CONF, HIGH_CONF = 0.60, 0.90


# ----------------------------------------------------------------------------- model
def load_metrics(name):
    path = METRIC_DIR / f"{name}_metrics.json"
    return json.load(open(path, encoding="utf-8")) if path.exists() else {}


def parse_args():
    best = json.load(open(METRIC_DIR / "best_model.json", encoding="utf-8"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=best["model"], choices=list(PREPROCESS))
    ap.add_argument("--share", action="store_true", help="Geçici herkese açık Gradio linki oluşturur")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true", help="Tarayıcıyı otomatik açma")
    return ap.parse_args()


args = parse_args()
MODEL_NAME = args.model
MODEL_PATH = MODEL_DIR / f"{MODEL_NAME}.keras"
if not MODEL_PATH.exists():
    raise SystemExit(
        f"Model dosyası bulunamadı: {MODEL_PATH}\n"
        f"Drive'daki DerinOgrenme/proje_cikti/models/{MODEL_NAME}.keras dosyasını "
        f"proje klasöründeki models/ içine kopyalayın."
    )

IMG_SIZE = INPUT_SIZE.get(MODEL_NAME, 224)
PRE = PREPROCESS[MODEL_NAME]
METRICS = load_metrics(MODEL_NAME)

print(f"Model yükleniyor: {MODEL_PATH.name} (giriş {IMG_SIZE}x{IMG_SIZE})")
model = keras.models.load_model(str(MODEL_PATH), compile=False)


def last_conv_layer(m):
    for layer in reversed(m.layers):
        if len(layer.output.shape) == 4:
            return layer.name
    raise ValueError("Grad-CAM için 4 boyutlu çıktı veren katman bulunamadı.")


CAM_LAYER = last_conv_layer(model)
grad_model = keras.Model(model.inputs, [model.get_layer(CAM_LAYER).output, model.output])
print("Grad-CAM katmanı:", CAM_LAYER)


def to_input(img_uint8):
    x = tf.image.resize(img_uint8, (IMG_SIZE, IMG_SIZE), antialias=True)
    x = tf.clip_by_value(tf.round(x), 0, 255)
    return PRE(tf.cast(x, tf.float32))[None]


def gradcam(img_uint8):
    x = to_input(img_uint8)
    with tf.GradientTape() as tape:
        conv, preds = grad_model(x, training=False)
        cls = int(tf.argmax(preds[0]))
        score = preds[:, cls]
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv[0] * weights, axis=-1))
    cam = (cam / (tf.reduce_max(cam) + 1e-8)).numpy()
    return cam, preds[0].numpy()


def overlay(img_uint8, cam, alpha=0.42):
    h, w = img_uint8.shape[:2]
    cam_r = tf.image.resize(cam[..., None], (h, w)).numpy()[..., 0]
    heat = mcm.jet(cam_r)[..., :3] * 255
    return np.clip((1 - alpha) * img_uint8 + alpha * heat, 0, 255).astype("uint8")


# ----------------------------------------------------------------------------- görünüm
def pct(p):
    """Yüzdeyi her yerde aynı biçimde yazar (başlık ve çubuklar aynı değeri gösterir)."""
    v = p * 100
    if v >= 99.95:
        return "%99,9+"
    if 0 < v < 0.05:
        return "%0,1'den az"
    return "%" + f"{v:.1f}".replace(".", ",")


def num(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def empty_html():
    return """
<div class="result result--empty">
  <p class="empty-title">Henüz bir fotoğraf yok</p>
  <p class="empty-text">Soldan bir yaprak fotoğrafı yükleyin ya da örneklerden birini seçin.
  Teşhis, olasılıklar ve modelin baktığı bölgeler burada görünecek.</p>
</div>"""


def result_html(p):
    order = np.argsort(p)[::-1]
    top = CLASS_NAMES[order[0]]
    conf = float(p[order[0]])
    if conf >= HIGH_CONF:
        level, level_cls = "Yüksek güven", "lvl-high"
    elif conf >= LOW_CONF:
        level, level_cls = "Orta güven", "lvl-mid"
    else:
        level, level_cls = "Düşük güven", "lvl-low"

    rows = []
    for rank, i in enumerate(order):
        c = CLASS_NAMES[i]
        width = max(float(p[i]) * 100, 0.6)
        rows.append(f"""
      <li class="bar{' bar--top' if rank == 0 else ''}">
        <span class="bar-name">{html.escape(TR_NAMES[c])}<span class="bar-latin">{c}</span></span>
        <span class="bar-value">{pct(float(p[i]))}</span>
        <span class="bar-track"><span class="bar-fill" style="width:{width:.2f}%"></span></span>
      </li>""")

    tip = ""
    if conf < LOW_CONF:
        tip = ('<p class="tip">Model kararsız. Fotoğrafı yaprağa daha yakından, net ve '
               'tek bir yaprak görünecek şekilde çekip tekrar deneyin.</p>')

    return f"""
<div class="result">
  <div class="verdict">
    <div>
      <p class="verdict-label">Teşhis</p>
      <h2 class="verdict-name">{html.escape(TR_NAMES[top])}</h2>
      <p class="verdict-desc">{html.escape(DESCRIPTIONS[top])}</p>
    </div>
    <div class="conf {level_cls}">
      <span class="conf-value">{pct(conf)}</span>
      <span class="conf-level">{level}</span>
    </div>
  </div>
  {tip}
  <ul class="bars" aria-label="Sınıf olasılıkları">{''.join(rows)}
  </ul>
</div>"""


def header_html():
    stats = [("Model", MODEL_LABELS.get(MODEL_NAME, MODEL_NAME)),
             ("Giriş", f"{IMG_SIZE}×{IMG_SIZE} px")]
    if METRICS:
        stats += [("Test doğruluğu", pct(METRICS["test_accuracy"])),
                  ("F1 (macro)", num(METRICS["f1_macro"])),
                  ("ROC AUC", num(METRICS["roc_auc_macro_ovr"]))]
    items = "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in stats)
    return f"""
<header class="masthead">
  <div class="masthead-text">
    <h1>Pirinç yaprağı hastalık teşhisi</h1>
    <p>Bir yaprak fotoğrafı yükleyin. Model, fotoğrafı dört hastalıktan biriyle eşleştirir ve
    kararını verirken yaprağın hangi bölgesine baktığını ısı haritasıyla gösterir.</p>
  </div>
  <dl class="stats">{items}</dl>
</header>"""


def about_md():
    m = METRICS
    lines = [
        f"**Model:** {MODEL_LABELS.get(MODEL_NAME, MODEL_NAME)} · **giriş:** {IMG_SIZE}×{IMG_SIZE} piksel · "
        f"**Grad-CAM katmanı:** `{CAM_LAYER}`",
        "",
    ]
    if m:
        lines += [
            "| Metrik (test seti, 1.288 görüntü) | Değer |",
            "|---|---|",
            f"| Accuracy | {pct(m['test_accuracy'])} |",
            f"| Balanced accuracy | {pct(m['balanced_accuracy'])} |",
            f"| MCC | {num(m['mcc'])} |",
            f"| F1 (macro) | {num(m['f1_macro'])} |",
            f"| ROC AUC (macro, OvR) | {num(m['roc_auc_macro_ovr'])} |",
            "",
        ]
    lines += [
        "Model, test setine bakılmadan **validation doğruluğuna göre** seçildi. "
        "En sık yapılan hata Blast lekelerinin kahverengi leke (Brownspot) ile karıştırılmasıdır.",
        "",
        "Isı haritasında kırmızı bölgeler modelin kararını en çok etkileyen alanlardır.",
    ]
    return "\n".join(lines)


def predict(img):
    if img is None:
        return empty_html(), None
    if isinstance(img, Image.Image):
        img = img.convert("RGB")
    img = np.asarray(img)[..., :3].astype("uint8")
    cam, p = gradcam(img)
    return result_html(p), overlay(img, cam)


EXAMPLE_FILES = ["Bacterialblight_1_*", "Blast_2_*", "Brownspot_1_*", "Tungro_1_*"]
examples = [str(p) for pat in EXAMPLE_FILES for p in DEMO_DIR.glob(pat)] if DEMO_DIR.exists() else []

# ----------------------------------------------------------------------------- tema
paddy = gr.themes.Color(
    c50="#eef5ef", c100="#d6e8d9", c200="#b0d2b6", c300="#84b78d", c400="#5c9a67",
    c500="#3f7d4b", c600="#30663b", c700="#26512f", c800="#1f4127", c900="#183320", c950="#0f2114",
    name="paddy",
)
theme = gr.themes.Base(
    primary_hue=paddy,
    secondary_hue=paddy,
    neutral_hue=gr.themes.colors.stone,
    radius_size=gr.themes.sizes.radius_md,
    font=[gr.themes.GoogleFont("Instrument Sans"), "Segoe UI", "system-ui", "sans-serif"],
    font_mono=["Consolas", "ui-monospace", "monospace"],
).set(
    body_background_fill="#f3f6f1",
    body_background_fill_dark="#121a15",
    block_background_fill="#ffffff",
    block_background_fill_dark="#1a251e",
    block_border_color="#dbe3d8",
    block_border_color_dark="#2b3a30",
    block_label_background_fill="#ffffff",
    block_label_background_fill_dark="#1a251e",
    block_shadow="none",
    button_primary_background_fill="#2f6b3c",
    button_primary_background_fill_hover="#26562f",
    button_primary_background_fill_dark="#5ea36b",
    button_primary_background_fill_hover_dark="#71b47d",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#0f1a12",
)

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700&display=swap');

:root {
  --ink: #1d2b21; --muted: #5d6b60; --line: #dbe3d8;
  --leaf: #2f6b3c; --leaf-soft: #e3efe4; --straw: #a4741b; --straw-soft: #f7ecd2;
  --rust: #9a4a2c; --rust-soft: #f6e3da; --track: #e9eee7;
  --display: 'Bricolage Grotesque', 'Segoe UI', system-ui, sans-serif;
}
.dark {
  --ink: #e4ece4; --muted: #9aa99d; --line: #2b3a30;
  --leaf: #7cc28a; --leaf-soft: #213328; --straw: #e0b65c; --straw-soft: #352c17;
  --rust: #e59474; --rust-soft: #3a2219; --track: #26342b;
}

.gradio-container { max-width: 1180px !important; margin: 0 auto !important; }
footer { display: none !important; }

/* başlık */
.masthead { display: flex; gap: 32px; align-items: flex-end; justify-content: space-between;
  padding: 28px 4px 22px; border-bottom: 1px solid var(--line); margin-bottom: 8px; flex-wrap: wrap; }
.masthead-text { max-width: 620px; }
.masthead h1 { font-family: var(--display); font-weight: 700; font-size: clamp(30px, 4vw, 44px);
  line-height: 1.02; letter-spacing: -0.02em; color: var(--ink); margin: 0 0 12px; }
.masthead p { color: var(--muted); font-size: 16px; line-height: 1.5; margin: 0; }
.stats { display: flex; flex-wrap: wrap; gap: 6px 26px; margin: 0; }
.stats div { min-width: 0; }
.stats dt { color: var(--muted); font-size: 12.5px; margin: 0; }
.stats dd { color: var(--ink); font-weight: 600; font-size: 15px; margin: 0; white-space: nowrap; }

/* sonuç kartı */
.result { padding: 22px 22px 18px; background: var(--block-background-fill);
  border: 1px solid var(--line); border-radius: var(--radius-lg, 10px); }
.result--empty { padding: 48px 26px; text-align: left; }
.empty-title { font-family: var(--display); font-size: 22px; font-weight: 500; color: var(--ink); margin: 0 0 8px; }
.empty-text { color: var(--muted); font-size: 15px; line-height: 1.55; margin: 0; max-width: 44ch; }

.verdict { display: grid; grid-template-columns: 1fr auto; gap: 20px; align-items: start;
  padding-bottom: 18px; border-bottom: 1px solid var(--line); }
.verdict-label { color: var(--muted); font-size: 13px; margin: 0 0 2px; }
.verdict-name { font-family: var(--display); font-weight: 700; font-size: 32px; line-height: 1.08;
  letter-spacing: -0.015em; color: var(--ink); margin: 0 0 8px; }
.verdict-desc { color: var(--muted); font-size: 14.5px; line-height: 1.5; margin: 0; max-width: 48ch; }

.conf { text-align: right; padding: 10px 14px; border-radius: 10px; min-width: 128px; }
.conf-value { display: block; font-family: var(--display); font-weight: 700; font-size: 30px;
  line-height: 1; font-variant-numeric: tabular-nums; }
.conf-level { display: block; font-size: 13px; margin-top: 6px; font-weight: 600; }
.lvl-high { background: var(--leaf-soft); color: var(--leaf); }
.lvl-mid  { background: var(--straw-soft); color: var(--straw); }
.lvl-low  { background: var(--rust-soft); color: var(--rust); }

.tip { margin: 14px 0 0; padding: 10px 12px; border-left: 3px solid var(--rust);
  background: var(--rust-soft); color: var(--ink); font-size: 14px; line-height: 1.45; border-radius: 4px; }

.bars { list-style: none; margin: 16px 0 0; padding: 0; display: grid; gap: 12px; }
.bar { display: grid; grid-template-columns: 1fr auto; gap: 5px 12px; align-items: baseline; }
.bar-name { color: var(--ink); font-size: 14.5px; }
.bar-latin { color: var(--muted); font-size: 12.5px; margin-left: 8px; }
.bar-value { color: var(--muted); font-size: 14px; font-variant-numeric: tabular-nums; }
.bar-track { grid-column: 1 / -1; height: 8px; background: var(--track); border-radius: 99px; overflow: hidden; }
.bar-fill { display: block; height: 100%; background: var(--muted); opacity: .45; border-radius: 99px; }
.bar--top .bar-name { font-weight: 600; }
.bar--top .bar-value { color: var(--ink); font-weight: 600; }
.bar--top .bar-fill { background: var(--leaf); opacity: 1; }
@media (prefers-reduced-motion: no-preference) {
  .bar-fill { animation: grow .45s ease-out both; transform-origin: left; }
  @keyframes grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
}

.cam-note { color: var(--muted); font-size: 13.5px; line-height: 1.45; padding: 2px 4px 0; }
.cam-note p { margin: 0; }
.disclaimer { color: var(--muted); font-size: 13px; padding: 14px 4px 24px; }
.disclaimer p { margin: 0; }

@media (max-width: 640px) {
  .verdict { grid-template-columns: 1fr; }
  .conf { text-align: left; }
  .verdict-name { font-size: 26px; }
}
"""

# ----------------------------------------------------------------------------- arayüz
with gr.Blocks(title="Pirinç Yaprağı Hastalık Teşhisi") as demo:
    gr.HTML(header_html())
    with gr.Row(equal_height=False):
        with gr.Column(scale=5, min_width=320):
            inp = gr.Image(type="numpy", label="Yaprak fotoğrafı", height=380,
                           sources=["upload", "clipboard", "webcam"])
            btn = gr.Button("Teşhis et", variant="primary", size="lg")
            if examples:
                gr.Examples(examples, inputs=inp, label="Örnek fotoğraflar (her hastalıktan bir tane)")
        with gr.Column(scale=7, min_width=320):
            out_html = gr.HTML(empty_html())
            out_cam = gr.Image(label="Modelin baktığı bölgeler (Grad-CAM)", height=320,
                               interactive=False, buttons=["download", "fullscreen"])
            gr.Markdown("Kırmızı ve sarı alanlar modelin kararını en çok etkileyen bölgelerdir. "
                        "İyi bir tahminde bu alanlar lekelerin üzerine düşer.", elem_classes="cam-note")
    with gr.Accordion("Model ve sonuçlar hakkında", open=False):
        gr.Markdown(about_md())
    gr.Markdown("Bu uygulama YAZ20411 Derin Öğrenme dersi için hazırlanmış bir eğitim projesidir; "
                "kesin teşhis için bir ziraat uzmanına danışın.", elem_classes="disclaimer")

    btn.click(predict, inputs=inp, outputs=[out_html, out_cam])
    inp.change(predict, inputs=inp, outputs=[out_html, out_cam])

if __name__ == "__main__":
    demo.launch(server_port=args.port, share=args.share, inbrowser=not args.no_browser, theme=theme, css=CSS)
