"""
metrics/, splits/ ve Rice Leaf Disease/ verilerinden tüm yüksek çözünürlüklü
grafikleri üretir ve YAZ20411 Derin Öğrenme dönem projesi Word raporunu
(Derin_Ogrenme_Proje_Raporu.docx) oluşturur.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    auc,
    confusion_matrix,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "Rice Leaf Disease"
SPLIT_DIR = ROOT / "splits"
METRIC_DIR = ROOT / "metrics"
FIG_DIR = ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DOCX = ROOT / "Derin_Ogrenme_Proje_Raporu.docx"

CLASS_NAMES = ["Bacterialblight", "Blast", "Brownspot", "Tungro"]
NUM_CLASSES = len(CLASS_NAMES)
SEED = 42

MODEL_ORDER = [
    "cnn_baseline",
    "cnn_optimized",
    "tl_EfficientNetB0",
    "tl_ResNet50",
    "tl_MobileNetV2",
    "tl_DenseNet121",
]
MODEL_LABELS = {
    "cnn_baseline": "Özel CNN (Baseline)",
    "cnn_optimized": "Özel CNN (Optimize)",
    "tl_EfficientNetB0": "EfficientNetB0",
    "tl_ResNet50": "ResNet50",
    "tl_MobileNetV2": "MobileNetV2",
    "tl_DenseNet121": "DenseNet121",
}

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 180,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
})


def savefig(name: str) -> Path:
    p = FIG_DIR / f"{name}.png"
    plt.savefig(p, bbox_inches="tight", dpi=180, facecolor="white")
    plt.close()
    return p


# =============================================================================
# 1. GRAFİKLERİN ÜRETİLMESİ
# =============================================================================
def generate_all_figures():
    splits = {s: pd.read_csv(SPLIT_DIR / f"{s}.csv") for s in ("train", "val", "test")}
    df_all = pd.concat([df.assign(split=s) for s, df in splits.items()], ignore_index=True)

    # 1.1 EDA Sınıf dağılımı
    counts = df_all.class_name.value_counts().reindex(CLASS_NAMES)
    plt.figure(figsize=(7, 3.8))
    colors = ["#2E5B88", "#3B7A9E", "#4A9D6B", "#E68A3E"]
    bars = plt.bar(counts.index, counts.values, color=colors, width=0.6)
    for bar, v in zip(bars, counts.values):
        plt.text(bar.get_x() + bar.get_width() / 2, v + 25, f"{v}", ha="center", fontweight="bold")
    plt.ylim(0, counts.max() * 1.15)
    plt.title("Veri Seti Sınıf Dağılımı (Toplam 5.932 Görüntü)")
    plt.ylabel("Görüntü Sayısı")
    plt.xlabel("")
    plt.grid(axis="y", alpha=0.25)
    savefig("eda_class_distribution")

    # 1.2 EDA Örnek görüntüler
    fig, axes = plt.subplots(4, 6, figsize=(12, 7.8))
    for r, cls in enumerate(CLASS_NAMES):
        sample = df_all[df_all.class_name == cls].sample(6, random_state=SEED)
        for c, p in enumerate(sample.path):
            axes[r, c].imshow(Image.open(RAW_DIR / p))
            axes[r, c].axis("off")
        axes[r, 0].set_title(cls, loc="left", fontsize=10, fontweight="bold")
    plt.suptitle("Sınıflara Göre Örnek Yaprak Görüntüleri", fontsize=12, fontweight="bold")
    plt.tight_layout()
    savefig("eda_samples")

    # 1.3 Kopya grup kanıtı
    fig, axes = plt.subplots(4, 8, figsize=(14, 6.8))
    for r, cls in enumerate(CLASS_NAMES):
        sub = df_all[df_all.class_name == cls]
        g = sub.groupby("group").size().idxmax()
        members = sub[sub.group == g].path.tolist()[:8]
        for c in range(8):
            axes[r, c].axis("off")
            if c < len(members):
                axes[r, c].imshow(Image.open(RAW_DIR / members[c]))
                axes[r, c].set_title(Path(members[c]).name[:18], fontsize=7)
    plt.suptitle("Aynı Orijinal Fotoğraftan Türetilmiş Görüntü Grupları (Her Satır = 1 Grup)",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    savefig("duplicate_groups")

    # 1.4 Split dağılımı
    tab = pd.DataFrame({s: splits[s].class_name.value_counts() for s in ("train", "val", "test")}).reindex(CLASS_NAMES)
    ax = tab.plot(kind="bar", figsize=(7.8, 4.0), rot=0, color=["#2E5B88", "#E68A3E", "#4A9D6B"])
    for container in ax.containers:
        ax.bar_label(container, fontsize=8, padding=2)
    plt.title("Sızıntısız Grup Bazlı Stratified Veri Bölme (Eğitim / Doğrulama / Test)")
    plt.ylabel("Görüntü Sayısı")
    plt.xlabel("")
    plt.legend(["Eğitim (%69.1)", "Doğrulama (%9.2)", "Test (%21.7)"])
    plt.grid(axis="y", alpha=0.25)
    savefig("split_distribution")

    # 1.5 Optuna grafikleri
    trials = pd.read_csv(METRIC_DIR / "optuna_trials.csv")
    comp = trials[trials.state == "COMPLETE"].sort_values("number")
    pruned = trials[trials.state == "PRUNED"]

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.3))
    ax[0].scatter(comp.number, comp.value, c="#2E5B88", s=45, label=f"Tamamlanan ({len(comp)})", zorder=3)
    if len(pruned) and pruned.value.notna().any():
        ax[0].scatter(pruned.number, pruned.value, c="#CCCCCC", marker="x", s=35,
                      label=f"Budanan / Pruned ({len(pruned)})", zorder=2)
    best_so_far = comp.value.cummax()
    ax[0].step(comp.number, best_so_far, where="post", c="#D62728", lw=2, label="En İyi Değer")
    ax[0].set_title("Optuna Optimizasyon Geçmişi (30 Deneme)")
    ax[0].set_xlabel("Deneme No")
    ax[0].set_ylabel("Validation Accuracy")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    # Optimizer & Kernel bazlı kutu / nokta karşılaştırma
    comp2 = comp.copy()
    comp2["k_opt"] = comp2["params_optimizer"].str.upper() + " / " + comp2["params_kernel_size"].astype(int).astype(str) + "x" + comp2["params_kernel_size"].astype(int).astype(str)
    order = list(comp2.groupby("k_opt")["value"].median().sort_values(ascending=False).index)
    groups = [comp2.loc[comp2["k_opt"] == k, "value"].values for k in order]
    bp_art = ax[1].boxplot(groups, tick_labels=order, patch_artist=True, widths=0.48,
                           medianprops=dict(color="#1B365D", lw=1.8))
    for patch in bp_art["boxes"]:
        patch.set_facecolor("#D6E4F0")
        patch.set_edgecolor("#2E5B88")
    for idx_g, vals in enumerate(groups, start=1):
        ax[1].scatter(np.full(len(vals), idx_g), vals, color="#1B365D", s=32, zorder=3)
    ax[1].set_title("Optimizer ve Kernel Boyutuna Göre Validation Accuracy")
    ax[1].set_xlabel("Optimizer / Kernel Boyutu")
    ax[1].set_ylabel("Validation Accuracy")
    ax[1].tick_params(axis="x", rotation=15)
    ax[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    savefig("optuna_analysis")

    # 1.6 Her model için history, CM ve ROC
    y_test = splits["test"].label.to_numpy()
    Yb = label_binarize(y_test, classes=range(NUM_CLASSES))

    for name in MODEL_ORDER:
        # History
        merged = METRIC_DIR / f"{name}_merged_history.json"
        hist_file = merged if merged.exists() else METRIC_DIR / f"{name}_history.json"
        hist = json.loads(hist_file.read_text(encoding="utf-8"))

        fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))
        ep = range(1, len(hist["loss"]) + 1)
        ax[0].plot(ep, hist["accuracy"], label="Eğitim Accuracy", lw=1.8)
        ax[0].plot(ep, hist["val_accuracy"], label="Doğrulama Accuracy", lw=1.8)
        if "fine_tune_start" in hist:
            ft = hist["fine_tune_start"]
            ax[0].axvline(ft + 0.5, ls=":", c="#E68A3E", lw=1.5, label=f"Fine-Tune Başlangıcı ({ft})")
            ax[1].axvline(ft + 0.5, ls=":", c="#E68A3E", lw=1.5, label=f"Fine-Tune Başlangıcı ({ft})")
        ax[0].set_title(f"{MODEL_LABELS[name]} – Accuracy Eğrisi")
        ax[0].set_xlabel("Epoch")
        ax[0].set_ylabel("Accuracy")
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.3)

        ax[1].plot(ep, hist["loss"], label="Eğitim Loss", lw=1.8)
        ax[1].plot(ep, hist["val_loss"], label="Doğrulama Loss", lw=1.8)
        best_ep = int(np.argmin(hist["val_loss"])) + 1
        ax[1].axvline(best_ep, ls="--", c="gray", lw=1.2, label=f"En İyi Epoch ({best_ep})")
        ax[1].set_title(f"{MODEL_LABELS[name]} – Loss Eğrisi")
        ax[1].set_xlabel("Epoch")
        ax[1].set_ylabel("Loss")
        ax[1].legend(fontsize=8)
        ax[1].grid(alpha=0.3)
        plt.tight_layout()
        savefig(f"{name}_history")

        # Confusion Matrix + ROC yan yana (raporda hem okunaklı hem kompakt)
        probs = np.load(METRIC_DIR / f"{name}_test_probs.npy")
        y_pred = probs.argmax(axis=1)
        cm = confusion_matrix(y_test, y_pred)

        fig, ax = plt.subplots(1, 2, figsize=(12.0, 4.5))
        im = ax[0].imshow(cm, interpolation="nearest", cmap="Blues")
        thresh = cm.max() / 2.0
        for ii in range(cm.shape[0]):
            for jj in range(cm.shape[1]):
                ax[0].text(jj, ii, f"{cm[ii, jj]}", ha="center", va="center", fontsize=10,
                           fontweight="bold" if ii == jj else "normal",
                           color="white" if cm[ii, jj] > thresh else "#222222")
        ax[0].set_xticks(range(NUM_CLASSES))
        ax[0].set_yticks(range(NUM_CLASSES))
        ax[0].set_xticklabels(CLASS_NAMES, rotation=20, ha="right")
        ax[0].set_yticklabels(CLASS_NAMES)
        ax[0].set_title(f"{MODEL_LABELS[name]} – Karmaşıklık Matrisi")
        ax[0].set_xlabel("Tahmin Edilen Sınıf")
        ax[0].set_ylabel("Gerçek Sınıf")

        fprs, tprs = [], []
        for i, cls in enumerate(CLASS_NAMES):
            fpr, tpr, _ = roc_curve(Yb[:, i], probs[:, i])
            fprs.append(fpr)
            tprs.append(tpr)
            ax[1].plot(fpr, tpr, lw=1.6, label=f"{cls} (AUC={auc(fpr, tpr):.4f})")
        fpr_m, tpr_m, _ = roc_curve(Yb.ravel(), probs.ravel())
        ax[1].plot(fpr_m, tpr_m, "k--", lw=1.5, label=f"Micro-avg (AUC={auc(fpr_m, tpr_m):.4f})")
        grid = np.unique(np.concatenate(fprs))
        mean_tpr = np.mean([np.interp(grid, f, t) for f, t in zip(fprs, tprs)], axis=0)
        ax[1].plot(grid, mean_tpr, "k:", lw=1.8, label=f"Macro-avg (AUC={auc(grid, mean_tpr):.4f})")
        ax[1].plot([0, 1], [0, 1], c="lightgray", lw=1)
        ax[1].set_title(f"{MODEL_LABELS[name]} – ROC Eğrileri (One-vs-Rest)")
        ax[1].set_xlabel("False Positive Rate")
        ax[1].set_ylabel("True Positive Rate")
        ax[1].legend(loc="lower right", fontsize=8)
        ax[1].grid(alpha=0.3)
        plt.tight_layout()
        savefig(f"{name}_cm_roc")

    # 1.7 Genel karşılaştırma grafikleri
    cmp = pd.read_csv(METRIC_DIR / "model_comparison.csv", index_col=0).loc[MODEL_ORDER]
    cmp_disp = cmp.copy()
    cmp_disp.index = [MODEL_LABELS[m] for m in cmp_disp.index]

    mcols = ["test_accuracy", "balanced_accuracy", "mcc", "f1_macro", "roc_auc_macro_ovr"]
    ax = cmp_disp[mcols].plot(kind="bar", figsize=(11.5, 4.6), rot=12, width=0.78,
                              color=["#1B365D", "#2E75B6", "#5B9BD5", "#E68A3E", "#4A9D6B"])
    plt.ylim(0.80, 1.01)
    plt.title("Tüm Modellerin Test Seti Performans Karşılaştırması", fontweight="bold")
    plt.ylabel("Skor")
    plt.legend(["Accuracy", "Balanced Acc", "MCC", "F1 (Macro)", "ROC AUC"], loc="lower right", ncol=5, fontsize=8)
    plt.grid(axis="y", alpha=0.3)
    savefig("comparison_metrics")

    fig, ax = plt.subplots(1, 2, figsize=(12.0, 4.6))
    for n, r in cmp.iterrows():
        ax[0].scatter(r.params / 1e6, r.test_accuracy * 100, s=110, zorder=3)
        offset = (-18, -14) if n == "tl_ResNet50" else (6, 4)
        ax[0].annotate(MODEL_LABELS[n], (r.params / 1e6, r.test_accuracy * 100),
                       textcoords="offset points", xytext=offset, fontsize=8.5)
    ax[0].set_xlabel("Parametre Sayısı (Milyon)")
    ax[0].set_ylabel("Test Accuracy (%)")
    ax[0].set_title("Doğruluk – Model Karmaşıklığı (Parametre)")
    ax[0].grid(alpha=0.3)

    for n in MODEL_ORDER:
        p = np.load(METRIC_DIR / f"{n}_test_probs.npy")
        fpr, tpr, _ = roc_curve(Yb.ravel(), p.ravel())
        ax[1].plot(fpr, tpr, lw=1.7, label=f"{MODEL_LABELS[n]} (AUC={auc(fpr, tpr):.4f})")
    ax[1].plot([0, 1], [0, 1], c="lightgray", lw=1)
    ax[1].set_xlabel("False Positive Rate")
    ax[1].set_ylabel("True Positive Rate")
    ax[1].set_title("Tüm Modeller – Micro-Average ROC Karşılaştırması")
    ax[1].legend(loc="lower right", fontsize=8)
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    savefig("comparison_tradeoff_roc")
    print("Tüm grafikler üretildi:", FIG_DIR)


# =============================================================================
# 2. WORD (.DOCX) RAPOR OLUŞTURMA YARDIMCILARI
# =============================================================================
NAVY = RGBColor(0x1B, 0x36, 0x5D)
BLUE = RGBColor(0x2E, 0x5B, 0x88)
GRAY = RGBColor(0x55, 0x55, 0x55)
DARK = RGBColor(0x22, 0x22, 0x22)


def set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def set_cell_margins(cell, top=60, bottom=60, left=100, right=100):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color="D0D7DE"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1B365D"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_page_number(run):
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def add_heading_styled(doc, text, level=1):
    p = doc.add_heading(text, level=level)
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    for r in p.runs:
        r.font.name = "Calibri"
        r.font.color.rgb = NAVY if level == 1 else BLUE
        if level == 1:
            r.font.size = Pt(15)
        elif level == 2:
            r.font.size = Pt(12.5)
        else:
            r.font.size = Pt(11)
    return p


def add_p(doc, text, bold_prefix=None, space_after=6, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Calibri"
        rb.font.size = Pt(10.5)
        rb.font.color.rgb = DARK
    r = p.add_run(text)
    r.italic = italic
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    r.font.color.rgb = DARK
    return p


def add_bullet(doc, text, bold_prefix=None):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.12
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Calibri"
        rb.font.size = Pt(10.5)
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    return p


def add_callout(doc, title, body, fill="EEF4FA", border="1B365D"):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, fill)
    set_cell_margins(cell, top=100, bottom=100, left=160, right=140)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="18" w:space="0" w:color="{border}"/>'
        f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        f'</w:tcBorders>'
    ))
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    r1 = p.add_run(title + "\n")
    r1.bold = True
    r1.font.name = "Calibri"
    r1.font.size = Pt(10.5)
    r1.font.color.rgb = NAVY
    r2 = p.add_run(body)
    r2.font.name = "Calibri"
    r2.font.size = Pt(10)
    r2.font.color.rgb = DARK
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_table(doc, headers, rows, font_size=9.2, right_align_cols=None, highlight_row=None):
    right_align_cols = set(right_align_cols or [])
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    # Header
    hdr = tbl.rows[0]
    trPr = hdr._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    for j, h in enumerate(headers):
        c = hdr.cells[j]
        set_cell_shading(c, "1B365D")
        set_cell_margins(c, top=70, bottom=70, left=70, right=70)
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j in right_align_cols else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(str(h))
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for i, row in enumerate(rows):
        tr = tbl.rows[i + 1]
        bg = "E8F5E9" if (highlight_row is not None and i == highlight_row) else ("F6F8FA" if i % 2 == 1 else None)
        for j, val in enumerate(row):
            c = tr.cells[j]
            if bg:
                set_cell_shading(c, bg)
            set_cell_margins(c, top=55, bottom=55, left=70, right=70)
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j in right_align_cols else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.name = "Calibri"
            r.font.size = Pt(font_size)
            if highlight_row is not None and i == highlight_row:
                r.bold = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return tbl


def add_figure(doc, filename: str, caption: str, width_inches=6.2):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG_DIR / filename), width=Inches(width_inches))

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    r = cap.add_run(caption)
    r.italic = True
    r.font.name = "Calibri"
    r.font.size = Pt(9.2)
    r.font.color.rgb = GRAY


def parse_classification_report(txt_path: Path):
    rows = []
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] in CLASS_NAMES:
            rows.append([parts[0], parts[1], parts[2], parts[3], parts[4]])
        elif len(parts) >= 5 and parts[0] in ("macro", "weighted") and parts[1] == "avg":
            rows.append([f"{parts[0]} avg", parts[2], parts[3], parts[4], parts[5]])
    return rows


# =============================================================================
# 3. RAPOR İÇERİĞİNİN OLUŞTURULMASI
# =============================================================================
def build_report():
    doc = Document()

    # Sayfa kenar boşlukları
    for section in doc.sections:
        section.top_margin = Cm(2.2)
        section.bottom_margin = Cm(2.2)
        section.left_margin = Cm(2.2)
        section.right_margin = Cm(2.2)
        section.different_first_page_header_footer = True

        # Üst bilgi (2. sayfadan itibaren)
        hp = section.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hp.add_run("YAZ20411 Derin Öğrenme – Pirinç Yaprak Hastalıkları Sınıflandırması (DATASET-3)")
        hr.font.name = "Calibri"
        hr.font.size = Pt(8.5)
        hr.font.color.rgb = GRAY

        # Alt bilgi (sayfa numarası)
        fp = section.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr1 = fp.add_run("Sayfa ")
        fr1.font.name = "Calibri"
        fr1.font.size = Pt(8.5)
        fr1.font.color.rgb = GRAY
        fr2 = fp.add_run()
        fr2.font.name = "Calibri"
        fr2.font.size = Pt(8.5)
        fr2.font.color.rgb = GRAY
        add_page_number(fr2)

    # Normal stil
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)

    # Verileri yükle
    split_sum = json.loads((METRIC_DIR / "split_summary.json").read_text(encoding="utf-8"))
    optuna_best = json.loads((METRIC_DIR / "optuna_best.json").read_text(encoding="utf-8"))
    best_model = json.loads((METRIC_DIR / "best_model.json").read_text(encoding="utf-8"))
    cmp = pd.read_csv(METRIC_DIR / "model_comparison.csv", index_col=0).loc[MODEL_ORDER]
    metrics = {m: json.loads((METRIC_DIR / f"{m}_metrics.json").read_text(encoding="utf-8")) for m in MODEL_ORDER}
    trials = pd.read_csv(METRIC_DIR / "optuna_trials.csv")

    # ------------------------------------------------------------------ KAPAK
    for _ in range(3):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("YAZ20411 DERİN ÖĞRENME\nDÖNEM PROJESİ RAPORU")
    r.bold = True
    r.font.name = "Calibri"
    r.font.size = Pt(22)
    r.font.color.rgb = NAVY

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_before = Pt(14)
    p2.paragraph_format.space_after = Pt(24)
    r2 = p2.add_run("Pirinç Yaprak Hastalıklarının Derin Öğrenme ve\nTransfer Öğrenme Yöntemleriyle Sınıflandırılması\n(DATASET-3: Rice Leaf Disease)")
    r2.font.name = "Calibri"
    r2.font.size = Pt(14.5)
    r2.font.color.rgb = BLUE

    add_table(
        doc,
        ["Bilgi", "Detay"],
        [
            ["Ders Kodu ve Adı", "YAZ20411 – Derin Öğrenme"],
            ["Proje Konusu", "DATASET-3: Rice Leaf Disease (4 Sınıflı Görüntü Sınıflandırma)"],
            ["Öğrenci Adı Soyadı / No", "[Adınız Soyadınız – Öğrenci Numaranız]"],
            ["Grup Üyeleri (varsa)", "[Grup Arkadaşlarınız / Bireysel]"],
            ["Ders Sorumlusu", "[Öğretim Üyesi Adı]"],
            ["Tarih", "Aralık 2026"],
        ],
        font_size=10.5,
    )

    doc.add_paragraph()
    add_callout(
        doc,
        "Proje Özeti – Temel Sonuçlar",
        "• 5.932 yaprak görüntüsü görsel benzerlik analiziyle 336 benzersiz sahneye gruplandırılmış, "
        "sıfır veri sızıntısıyla (ortak grup = 0, test–eğitim maks. korelasyon = 0,9466 < 0,95) bölünmüştür.\n"
        "• Özel CNN mimarisi Optuna (TPE + MedianPruner, 30 deneme, 9 hiperparametre) ile optimize edilerek "
        "test doğruluğu %88,90'dan %92,70'e (MCC: 0,9029, ROC AUC: 0,9812) yükseltilmiştir.\n"
        "• Keras Applications üzerinden 4 farklı mimari ailesi (EfficientNetB0, ResNet50, MobileNetV2, DenseNet121) "
        "karşılaştırılmış; test setinde Özel CNN (Optimize) %92,70 ile birinci, EfficientNetB0 %91,30 ile ikinci olmuştur.\n"
        "• Grad-CAM açıklanabilirlik ısı haritası içeren etkileşimli Gradio web uygulaması geliştirilmiştir.",
    )
    doc.add_page_break()

    # ------------------------------------------------------------------ 1. ÖZET & AMAÇ
    add_heading_styled(doc, "1. Projenin Amacı ve Kapsamı", level=1)
    add_p(
        doc,
        "Pirinç, dünya nüfusunun büyük bir bölümünün temel besin kaynağıdır ve yaprak hastalıkları tarımsal verimde ciddi "
        "kayıplara yol açmaktadır. Hastalıkların sahada hızlı ve doğru teşhis edilmesi, zamanında müdahale ve gereksiz "
        "ilaç kullanımının önlenmesi açısından kritik öneme sahiptir. Bu dönem projesinin amacı, pirinç yapraklarına ait "
        "görüntüleri dört hastalık sınıfına (Bacterialblight, Blast, Brownspot, Tungro) ayırabilen yüksek başarımlı derin "
        "öğrenme modelleri geliştirmek, özgün CNN mimarisi ile Transfer Learning modellerini kapsamlı değerlendirme "
        "metrikleriyle karşılaştırmak ve elde edilen en başarılı modellerden birini gerçek bir kullanıcı uygulamasına "
        "dönüştürmektir.",
    )
    add_p(doc, "Proje kapsamında aşağıdaki aşamalar sistematik olarak gerçekleştirilmiştir:")
    add_bullet(doc, "Veri setinin keşifsel analizi ve veri seti içinde hazır bulunan artırılmış kopyaların tespiti.", "Veri Analizi ve Sızıntı Önleme: ")
    add_bullet(doc, "Görsel benzerlik tabanlı gruplama ve StratifiedGroupKFold ile %70 / %10 / %20 oranında sızıntısız bölme.", "Veri Bölme: ")
    add_bullet(doc, "Conv2D, BatchNorm, ReLU, MaxPooling, Dropout, Global Average Pooling ve Softmax katmanlarından oluşan özgün CNN tasarımı.", "Özel CNN: ")
    add_bullet(doc, "Optuna (TPE + MedianPruner) ile 9 hiperparametrenin 30 deneme boyunca yalnızca doğrulama seti üzerinden optimizasyonu.", "Hiperparametre Optimizasyonu: ")
    add_bullet(doc, "Keras Applications kütüphanesinden EfficientNetB0, ResNet50, MobileNetV2 ve DenseNet121 modellerinin eğitimi.", "Transfer Learning: ")
    add_bullet(doc, "Accuracy, Balanced Accuracy, MCC, Precision, Recall, F1-Score, ROC AUC, Karmaşıklık Matrisi ve ROC eğrileriyle kapsamlı kıyaslama.", "Değerlendirme: ")
    add_bullet(doc, "Grad-CAM ısı haritası destekli etkileşimli Gradio web uygulamasının geliştirilmesi.", "Kullanıcı Uygulaması: ")

    # ------------------------------------------------------------------ 2. VERİ SETİ VE EDA
    add_heading_styled(doc, "2. Veri Seti ve Keşifsel Veri Analizi (EDA)", level=1)
    add_p(
        doc,
        "Projede DATASET-3 (Rice Leaf Disease) görüntü veri seti kullanılmıştır. Veri seti 300×300 piksel boyutunda "
        "RGB JPEG formatında toplam 5.932 görüntü ve 4 hastalık sınıfından oluşmaktadır. Sınıf dağılımı görece dengelidir "
        "(en küçük sınıf Tungro 1.308 görüntü, en büyük sınıf Brownspot 1.600 görüntü).",
    )
    add_table(
        doc,
        ["Sınıf Adı", "Türkçe Karşılığı", "Görüntü Sayısı", "Oran (%)", "Benzersiz Sahne (Grup)"],
        [
            ["Bacterialblight", "Bakteriyel Yaprak Yanıklığı", "1.584", "26,7%", "75"],
            ["Blast", "Pirinç Yanıklığı (Blast)", "1.440", "24,3%", "79"],
            ["Brownspot", "Kahverengi Leke", "1.600", "27,0%", "100"],
            ["Tungro", "Tungro Virüsü", "1.308", "22,0%", "82"],
            ["TOPLAM", "4 Hastalık Sınıfı", "5.932", "100,0%", "336"],
        ],
        right_align_cols={2, 3, 4},
        highlight_row=4,
    )
    add_figure(doc, "eda_class_distribution.png", "Şekil 1: Rice Leaf Disease veri seti sınıf dağılımı.", width_inches=5.2)
    add_figure(doc, "eda_samples.png", "Şekil 2: Dört hastalık sınıfından örnek yaprak görüntüleri.", width_inches=6.2)

    # ------------------------------------------------------------------ 3. SIZINTISIZ BÖLME
    add_heading_styled(doc, "3. Kopya Görüntü Tespiti ve Sızıntısız Veri Bölme", level=1)
    add_p(
        doc,
        "Keşifsel analiz sırasında proje açısından kritik bir bulguya ulaşılmıştır: ham veri seti hâlihazırda artırılmış "
        "(augmented) kopyalar içermektedir. Örneğin BLAST1_001, BLAST2_001, BLAST3_001 ve BLAST9_001 dosyaları aynı "
        "fotoğrafın 90°/180°/270° döndürülmüş ve yansıtılmış varyantlarıdır. Benzer şekilde BROWNSPOT1_001 ile "
        "BROWNSPOT1_200 aynı yaprağa aittir ve TUNGRO1_257–269 dosyaları ardışık çekilmiş neredeyse özdeş karelerdir. "
        "Rastgele bölme yapıldığı takdirde aynı orijinal yaprak hem eğitim hem de test kümesine düşecek, bu da proje "
        "kurallarını ihlal ederek gerçeği yansıtmayan (%99+) sahte doğruluk değerlerine yol açacaktır.",
    )
    add_p(doc, "Bu sorunu dosya adlarına güvenmeden görsel içerik üzerinden çözmek için aşağıdaki yöntem uygulanmıştır:")
    add_bullet(doc, "Her görüntü 16×16 gri tonlamalıya küçültülerek z-normalize edilmiştir.", "1. Özet Temsil: ")
    add_bullet(doc, "Her görüntünün 8 dihedral (D4) dönüşümü (4 döndürme × yansıma) üretilmiştir.", "2. D4 Varyantları: ")
    add_bullet(doc, "Aynı sınıf içinde herhangi bir D4 varyantıyla Pearson korelasyonu 0,95'in üzerinde olan görüntüler Union-Find algoritmasıyla aynı gruba bağlanmıştır. Bu işlem sonunda 5.932 görüntünün gerçekte 336 benzersiz sahneden türediği belirlenmiştir.", "3. Görsel Gruplama: ")
    add_bullet(doc, "Gruplar StratifiedGroupKFold (seed=42) ile bölünmüştür: önce 5 katlı bölme ile test (%20 hedefi), ardından kalan kısımda 8 katlı bölme ile doğrulama (%10 hedefi) ve eğitim (%70 hedefi) ayrılmıştır.", "4. Grup Bazlı Bölme: ")

    add_figure(doc, "duplicate_groups.png", "Şekil 3: Görsel korelasyon ile tespit edilen kopya grupları (her satır aynı orijinal fotoğraftan türetilmiştir).", width_inches=6.3)

    c_tr = split_sum["counts"]["train"]
    c_va = split_sum["counts"]["val"]
    c_te = split_sum["counts"]["test"]
    r_tr = split_sum["ratios_percent"]["train"]
    r_va = split_sum["ratios_percent"]["val"]
    r_te = split_sum["ratios_percent"]["test"]
    split_rows = []
    for cls in CLASS_NAMES + ["TOPLAM"]:
        tot = c_tr[cls] + c_va[cls] + c_te[cls]
        split_rows.append([
            cls,
            f"{c_tr[cls]} ({r_tr[cls]}%)",
            f"{c_va[cls]} ({r_va[cls]}%)",
            f"{c_te[cls]} ({r_te[cls]}%)",
            str(tot),
        ])
    add_table(
        doc,
        ["Sınıf", "Eğitim (%70 Hedef)", "Doğrulama (%10 Hedef)", "Test (%20 Hedef)", "Toplam"],
        split_rows,
        right_align_cols={1, 2, 3, 4},
        highlight_row=4,
    )
    add_figure(doc, "split_distribution.png", "Şekil 4: Grup bazlı stratified bölme sonrası sınıf dağılımı.", width_inches=5.4)
    add_callout(
        doc,
        "Otomatik Veri Sızıntısı Doğrulaması",
        f"• Eğitim ∩ Doğrulama ortak grup sayısı: {split_sum['common_groups']['train∩val']}\n"
        f"• Eğitim ∩ Test ortak grup sayısı: {split_sum['common_groups']['train∩test']}\n"
        f"• Doğrulama ∩ Test ortak grup sayısı: {split_sum['common_groups']['val∩test']}\n"
        f"• Test → Eğitim arasındaki en yüksek 8-yönlü görsel korelasyon: {split_sum['test_train_max_corr']:.4f} "
        f"(eşik: {split_sum['corr_threshold']}; eşik üstü test görüntüsü: 0).",
    )

    # ------------------------------------------------------------------ 4. ÖN İŞLEME VE BOYUT SEÇİMİ
    add_heading_styled(doc, "4. Giriş Boyutu Seçimi, Ön İşleme ve Veri Artırma", level=1)
    add_p(
        doc,
        "Ham görüntüler 300×300 çözünürlüğündedir. Proje gereksinimleri doğrultusunda giriş boyutları model ailesine göre "
        "bilinçli olarak belirlenmiştir:",
    )
    add_bullet(
        doc,
        "Özel CNN modelleri (baseline, 30 denemelik Optuna araması ve final model) için 128×128 piksel tercih edilmiştir. "
        "Bu çözünürlük, yaprak üzerindeki lezyon doku ve renk farklarını korurken GPU bellek kullanımını ve özellikle "
        "hiperparametre aramasının hesaplama maliyetini 3 kat azaltarak geniş bir arama uzayının taranmasını mümkün kılmıştır. "
        "Görüntüler [0, 1] aralığına ölçeklenmiştir (x / 255).",
        "Özel CNN – 128×128×3: ",
    )
    add_bullet(
        doc,
        "EfficientNetB0, ResNet50, MobileNetV2 ve DenseNet121 modelleri ImageNet veri seti üzerinde 224×224 çözünürlükle "
        "ön-eğitildikleri için bu modellerde 224×224×3 giriş boyutu kullanılmış ve her model için Keras'ın kendi "
        "preprocess_input normalizasyon fonksiyonu uygulanmıştır.",
        "Transfer Learning – 224×224×3: ",
    )
    add_p(
        doc,
        "Veri artırma (Data Augmentation) katmanı (RandomFlip yatay/dikey, RandomRotation ±%15, RandomZoom ±%15, "
        "RandomContrast ±%20, RandomBrightness ±%15) yalnızca eğitim veri hattına eklenmiştir. Doğrulama ve test "
        "kümelerine kesinlikle rastgele dönüşüm uygulanmamış; yalnızca yeniden boyutlandırma ve normalizasyon yapılmıştır.",
    )

    # ------------------------------------------------------------------ 5. ÖZEL CNN BASELINE
    add_heading_styled(doc, "5. Özel CNN Mimarisi ve Baseline Sonuçları", level=1)
    add_p(
        doc,
        "Özgün CNN mimarisi modüler blok yapısında tasarlanmıştır. Her konvolüsyonel blok ardışık iki Conv2D → "
        "BatchNormalization → ReLU katmanı ile ardından gelen MaxPooling2D ve uzamsal Dropout katmanlarından oluşur. "
        "Filtre sayısı her blokta iki katına çıkar (32 → 64 → 128 → 256). Flatten yerine Global Average Pooling (GAP) "
        "kullanılarak parametre sayısı düşürülmüş ve aşırı öğrenme (overfitting) riski azaltılmıştır. Çıkış katmanında "
        "4 sınıf için Softmax aktivasyonu, kayıp fonksiyonu olarak Categorical Cross-Entropy kullanılmıştır.",
    )
    add_table(
        doc,
        ["Blok / Katman", "Yapı", "Baseline Değerleri", "Optimize Değerleri"],
        [
            ["Giriş", "RGB Görüntü", "128 × 128 × 3", "128 × 128 × 3"],
            ["Konvolüsyon Blokları", "2×(Conv2D + BN + ReLU) + MaxPool + Drop", "4 blok, 32→256 filtre, 3×3", "4 blok, 32→256 filtre, 5×5"],
            ["Öznitelik Özetleme", "GlobalAveragePooling2D", "256 boyutlu vektör", "256 boyutlu vektör"],
            ["Tam Bağlı Katman", "Dense (ReLU, L2) + Dropout", "128 nöron, Drop 0,30", "128 nöron, Drop 0,30"],
            ["Çıkış Katmanı", "Dense (Softmax)", "4 sınıf", "4 sınıf"],
            ["Optimizer / LR / BS", "Adam, Categorical Cross-Entropy", "Adam, lr=1e-3, BS=32", "Adam, lr=3,82e-4, BS=16"],
            ["Toplam Parametre", "Eğitilebilir + BN", "1.208.548", "3.290.852"],
        ],
    )
    add_p(
        doc,
        "Eğitim sürecinde EarlyStopping (val_loss, patience=8, restore_best_weights=True), ModelCheckpoint (en iyi "
        "val_loss ağırlıklarını kaydetme), ReduceLROnPlateau ve CSVLogger kullanılmıştır. Baseline CNN 19. epoch'ta "
        "erken durdurma ile sonlanmış; Eğitim Doğruluğu %97,37, Doğrulama Doğruluğu %90,83 ve Test Doğruluğu %88,90 "
        "olarak ölçülmüştür (Balanced Acc: %88,90, MCC: 0,8550, F1-Macro: 0,8845, ROC AUC: 0,9657).",
    )
    add_figure(doc, "cnn_baseline_history.png", "Şekil 5: Özel CNN (Baseline) eğitim ve doğrulama Accuracy / Loss grafikleri.", width_inches=6.2)
    add_figure(doc, "cnn_baseline_cm_roc.png", "Şekil 6: Özel CNN (Baseline) test seti Karmaşıklık Matrisi ve ROC eğrileri.", width_inches=6.2)
    add_table(
        doc,
        ["Sınıf", "Precision", "Recall", "F1-Score", "Destek (Support)"],
        parse_classification_report(METRIC_DIR / "cnn_baseline_classification_report.txt"),
        right_align_cols={1, 2, 3, 4},
    )

    # ------------------------------------------------------------------ 6. OPTUNA HPO
    add_heading_styled(doc, "6. Hiperparametre Optimizasyonu (Optuna)", level=1)
    add_p(
        doc,
        "Proje dokümanında en az 4 hiperparametrenin optimize edilmesi istenmektedir. Bu çalışmada daha kapsamlı bir "
        "iyileştirme amacıyla 9 hiperparametre (Learning Rate, Batch Size, Optimizer, Dropout Rate, İlk Blok Filtre Sayısı, "
        "Kernel Boyutu, Dense Nöron Sayısı, Weight Decay / L2 ve Blok Sayısı) Optuna çerçevesi ile optimize edilmiştir. "
        "Arama stratejisi olarak Tree-structured Parzen Estimator (TPE) ve kötü giden denemeleri erken sonlandırmak için "
        "MedianPruner (n_startup_trials=5, n_warmup_steps=5) kullanılmıştır. Test seti bu aşamada kesinlikle "
        "kullanılmamış; amaç fonksiyonu yalnızca Validation Accuracy olarak tanımlanmıştır.",
    )
    bp = optuna_best["best_params"]
    add_table(
        doc,
        ["Hiperparametre", "Arama Uzayı", "En İyi Değer (Deneme #1)"],
        [
            ["Learning Rate", "1e-4 – 1e-2 (log-uniform)", f"{bp['lr']:.6f}"],
            ["Batch Size", "{16, 32, 64}", str(bp["batch_size"])],
            ["Optimizer", "{Adam, SGD, RMSprop}", bp["optimizer"].upper()],
            ["Dropout Rate", "0,20 – 0,50 (adım 0,05)", f"{bp['dropout']:.2f}"],
            ["İlk Blok Filtre Sayısı", "{16, 32, 64}", str(bp["filters"])],
            ["Kernel Boyutu", "{3×3, 5×5}", f"{bp['kernel_size']}×{bp['kernel_size']}"],
            ["Dense Nöron Sayısı", "{64, 128, 256}", str(bp["dense_units"])],
            ["Weight Decay (L2)", "1e-5 – 1e-3 (log-uniform)", f"{bp['weight_decay']:.2e}"],
            ["Konvolüsyon Blok Sayısı", "{3, 4}", str(bp["n_blocks"])],
        ],
    )
    n_comp = int((trials.state == "COMPLETE").sum())
    n_prun = int((trials.state == "PRUNED").sum())
    add_p(
        doc,
        f"Toplam 30 deneme gerçekleştirilmiştir; bunların {n_comp}'sı tamamlanmış, {n_prun}'ü MedianPruner tarafından "
        f"erken budanarak önemli ölçüde hesaplama süresi tasarrufu sağlanmıştır. En iyi 5 denemenin tamamının Adam "
        f"optimizer, 5×5 kernel ve 4 konvolüsyon bloğu seçmesi; ilk 4 denemenin tamamının batch_size=16 ve filters=32 "
        f"üzerinde birleşmesi arama sürecinin tutarlı biçimde yakınsadığını göstermektedir. En yüksek doğrulama "
        f"doğruluğu %{optuna_best['best_val_accuracy']*100:.2f} olmuştur.",
    )
    top5 = trials[trials.state == "COMPLETE"].sort_values("value", ascending=False).head(5)
    top5_rows = [
        [
            f"#{int(r.number)}",
            f"{r.value:.4f}",
            f"{r.params_lr:.5f}",
            str(int(r.params_batch_size)),
            str(r.params_optimizer).upper(),
            f"{r.params_dropout:.2f}",
            f"{int(r.params_filters)}",
            f"{int(r.params_kernel_size)}×{int(r.params_kernel_size)}",
            f"{int(r.params_dense_units)}",
        ]
        for _, r in top5.iterrows()
    ]
    add_table(
        doc,
        ["Deneme", "Val Acc", "LR", "BS", "Opt.", "Drop", "Filtre", "Kernel", "Dense"],
        top5_rows,
        font_size=8.8,
        right_align_cols={1, 2, 3, 5, 6, 8},
        highlight_row=0,
    )
    add_figure(doc, "optuna_analysis.png", "Şekil 7: Optuna optimizasyon geçmişi (sol) ve optimizer/kernel kombinasyonlarının başarımı (sağ).", width_inches=6.3)

    # ------------------------------------------------------------------ 7. FINAL OPTIMIZE CNN
    add_heading_styled(doc, "7. Optimize Edilmiş Final CNN Sonuçları", level=1)
    m_opt = metrics["cnn_optimized"]
    m_base = metrics["cnn_baseline"]
    add_p(
        doc,
        f"Optuna tarafından belirlenen en iyi hiperparametrelerle (5×5 kernel, 4 blok, Adam lr=3,82e-4, batch_size=16, "
        f"dropout=0,30) final CNN modeli en fazla 80 epoch (EarlyStopping patience=10) ile eğitilmiş ve 34. epoch'ta "
        f"tamamlanmıştır. Test seti değerlendirmesinde model %{m_opt['test_accuracy']*100:.2f} doğruluk (baseline'a göre "
        f"+{(m_opt['test_accuracy']-m_base['test_accuracy'])*100:.2f} puan artış), %{m_opt['balanced_accuracy']*100:.2f} "
        f"Balanced Accuracy, {m_opt['mcc']:.4f} MCC, {m_opt['f1_macro']:.4f} F1-Macro ve {m_opt['roc_auc_macro_ovr']:.4f} "
        f"ROC AUC elde ederek tüm modeller arasında test setinde birinci sıraya yerleşmiştir. 5×5 çekirdek boyutunun, "
        f"yaprak yüzeyindeki uzun şerit ve leke dokularını 3×3 çekirdeğe kıyasla daha geniş bir alıcı alanla "
        f"yakalayabilmesi bu başarım artışında belirleyici olmuştur.",
    )
    add_figure(doc, "cnn_optimized_history.png", "Şekil 8: Özel CNN (Optimize) eğitim ve doğrulama Accuracy / Loss grafikleri.", width_inches=6.2)
    add_figure(doc, "cnn_optimized_cm_roc.png", "Şekil 9: Özel CNN (Optimize) test seti Karmaşıklık Matrisi ve ROC eğrileri.", width_inches=6.2)
    add_table(
        doc,
        ["Sınıf", "Precision", "Recall", "F1-Score", "Destek (Support)"],
        parse_classification_report(METRIC_DIR / "cnn_optimized_classification_report.txt"),
        right_align_cols={1, 2, 3, 4},
    )

    # ------------------------------------------------------------------ 8. TRANSFER LEARNING
    add_heading_styled(doc, "8. Transfer Learning Modelleri", level=1)
    add_p(
        doc,
        "Keras Applications (keras.io/api/applications) üzerinden mimari çeşitlilik gözetilerek 4 farklı önceden eğitilmiş "
        "model seçilmiştir: EfficientNetB0 (bileşik ölçekleme), ResNet50 (artık/residual bağlantılar), MobileNetV2 "
        "(ters artık ve derinlik ayrılabilir konvolüsyonlar) ve DenseNet121 (yoğun katman bağlantıları). Proje "
        "dokümanında belirtildiği üzere Transfer Learning modelleri için hiperparametre optimizasyonu yapılmamış, "
        "tüm modeller aynı iki aşamalı standart protokolle eğitilmiştir:",
    )
    add_bullet(doc, "ImageNet ağırlıkları yüklenip gövde dondurulmuş; üzerine GlobalAveragePooling2D → Dropout(0,30) → Dense(4, Softmax) sınıflandırma başlığı eklenerek Adam(1e-3), batch_size=32 ile en fazla 15 epoch eğitilmiştir.", "Aşama 1 (Öznitelik Çıkarımı): ")
    add_bullet(doc, "Gövdenin son 30 katmanı (BatchNormalization katmanları sabit bırakılarak) çözülmüş ve Adam(1e-5) ile en fazla 15 epoch ince ayar (fine-tuning) uygulanmıştır.", "Aşama 2 (İnce Ayar): ")

    tl_notes = {
        "tl_EfficientNetB0": "Transfer Learning modelleri arasında en yüksek test doğruluğunu (%91,30), en yüksek MCC'yi (0,8829) ve en yüksek F1-Macro skorunu (0,9108) elde etmiştir. 4,05M parametreyle yüksek verimlilik sunmuş; Tungro sınıfında %100, Bacterialblight sınıfında %98,67 duyarlılığa ulaşmıştır.",
        "tl_ResNet50": "23,60M parametreyle projedeki en büyük modeldir. 16 epoch sonunda %90,30 test doğruluğu, 0,8695 MCC ve 0,9739 ROC AUC elde etmiştir. Eğitim süresi görece kısa olmasına karşın çıkarım süresi (3,25 ms/görüntü) hafif modellere göre belirgin biçimde yüksektir.",
        "tl_MobileNetV2": "2,26M parametre ile en hafif Transfer Learning modelidir. Doğrulama kümesinde tüm modellerin en yüksek skorunu (%97,61) elde etmiş, test kümesinde ise %88,12 doğruluk ve 0,9788 ROC AUC (en yüksek 2. ROC AUC) göstermiştir.",
        "tl_DenseNet121": "7,04M parametreyle yoğun özellik yeniden kullanımı sayesinde %90,61 test doğruluğu, 0,8732 MCC ve 0,9031 F1-Macro elde ederek Transfer Learning modelleri arasında ikinci sırayı almıştır.",
    }

    fig_idx = 10
    for idx, tl in enumerate(["tl_EfficientNetB0", "tl_ResNet50", "tl_MobileNetV2", "tl_DenseNet121"], start=1):
        add_heading_styled(doc, f"8.{idx}. {MODEL_LABELS[tl]}", level=2)
        m = metrics[tl]
        add_p(
            doc,
            f"{tl_notes[tl]} (Train Acc: %{m['train_accuracy']*100:.2f}, Val Acc: %{m['val_accuracy']*100:.2f}, "
            f"Test Acc: %{m['test_accuracy']*100:.2f}, Balanced Acc: %{m['balanced_accuracy']*100:.2f}, "
            f"MCC: {m['mcc']:.4f}, F1-Macro: {m['f1_macro']:.4f}, ROC AUC: {m['roc_auc_macro_ovr']:.4f}).",
        )
        add_figure(doc, f"{tl}_history.png", f"Şekil {fig_idx}: {MODEL_LABELS[tl]} eğitim ve doğrulama eğrileri.", width_inches=6.0)
        fig_idx += 1
        add_figure(doc, f"{tl}_cm_roc.png", f"Şekil {fig_idx}: {MODEL_LABELS[tl]} test seti Karmaşıklık Matrisi ve ROC eğrileri.", width_inches=6.0)
        fig_idx += 1
        add_table(
            doc,
            ["Sınıf", "Precision", "Recall", "F1-Score", "Destek"],
            parse_classification_report(METRIC_DIR / f"{tl}_classification_report.txt"),
            font_size=8.8,
            right_align_cols={1, 2, 3, 4},
        )

    # ------------------------------------------------------------------ 9. KARŞILAŞTIRMA VE HATA ANALİZİ
    add_heading_styled(doc, "9. Modellerin Karşılaştırılması ve Hata Analizi", level=1)
    add_p(
        doc,
        "Aşağıdaki tabloda geliştirilen 6 modelin eğitim, doğrulama ve test performans metrikleri ile parametre sayısı, "
        "çıkarım süresi ve eğitim süresi bir arada sunulmaktadır.",
    )
    cmp_rows = []
    for m in MODEL_ORDER:
        r = cmp.loc[m]
        cmp_rows.append([
            MODEL_LABELS[m],
            f"{r.train_accuracy*100:.2f}%",
            f"{r.val_accuracy*100:.2f}%",
            f"{r.test_accuracy*100:.2f}%",
            f"{r.balanced_accuracy*100:.2f}%",
            f"{r.mcc:.4f}",
            f"{r.precision_macro:.4f}",
            f"{r.recall_macro:.4f}",
            f"{r.f1_macro:.4f}",
            f"{r.roc_auc_macro_ovr:.4f}",
            f"{r.params/1e6:.2f}M",
            f"{r.inference_ms_per_image:.2f}",
        ])
    add_table(
        doc,
        ["Model", "Train", "Val", "Test", "Bal.Acc", "MCC", "Prec.", "Rec.", "F1", "AUC", "Param", "ms/img"],
        cmp_rows,
        font_size=8.0,
        right_align_cols={1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11},
        highlight_row=1,  # cnn_optimized
    )
    add_figure(doc, "comparison_metrics.png", f"Şekil {fig_idx}: Altı modelin test seti metriklerinin karşılaştırması.", width_inches=6.3)
    fig_idx += 1
    add_figure(doc, "comparison_tradeoff_roc.png", f"Şekil {fig_idx}: Parametre sayısı–doğruluk dengesi (sol) ve tüm modellerin ROC karşılaştırması (sağ).", width_inches=6.3)
    fig_idx += 1

    add_heading_styled(doc, "9.1. Temel Bulgular ve Hata Analizi", level=2)
    add_bullet(
        doc,
        "Optuna ile optimize edilen Özel CNN (%92,70 test doğruluğu, 0,9029 MCC, 0,9812 ROC AUC), optimize edilmemiş "
        "4 Transfer Learning modelinin tamamını geride bırakmıştır. Üstelik bunu ResNet50'nin yedide biri kadar "
        "parametreyle (3,29M vs 23,60M) ve 3,4 kat daha hızlı çıkarım süresiyle (0,95 ms vs 3,25 ms) başarmıştır.",
        "Hiperparametre Optimizasyonunun Etkisi: ",
    )
    add_bullet(
        doc,
        "Tüm modellerde Tungro sınıfı en yüksek doğrulukla tanınmıştır (4 Transfer Learning modelinin tamamında %100 "
        "F1-Score; Özel CNN'de %96,94 F1). Buna karşın Blast sınıfı tüm modellerde en zorlu sınıf olmuş (recall %65–71) "
        "ve hataların büyük kısmı görsel olarak benzer kahverengi nekrotik lezyonlara sahip Brownspot sınıfıyla "
        "karışmasından kaynaklanmıştır. Özel CNN (Optimize), Blast sınıfında %97,14 precision ve 0,8193 F1-Score ile "
        "en iyi sınıf ayrımını sağlamıştır.",
        "Sınıf Bazlı Hata Analizi: ",
    )
    add_bullet(
        doc,
        "Proje kuralına sıkı biçimde uyularak test veri seti model seçiminde hiç kullanılmamış; uygulama modeli yalnızca "
        "Validation Accuracy'ye göre otomatik seçilmiştir (MobileNetV2, Val: %97,61). Doğrulama (%97,61) ile Test "
        "(%88,12) arasındaki fark, grup bazlı bölme nedeniyle doğrulama kümesinin yaklaşık 33 benzersiz sahneden "
        "oluşmasından kaynaklanan doğal örneklem varyansını yansıtmaktadır. Bu bulgu, sınırlı benzersiz sahneye sahip "
        "veri setlerinde gelecekte k-katlı çapraz doğrulama (k-fold CV) ile model seçiminin daha kararlı olacağını "
        "göstermektedir.",
        "Model Seçimi ve Genelleme Değerlendirmesi: ",
    )

    # ------------------------------------------------------------------ 10. KULLANICI UYGULAMASI
    add_heading_styled(doc, "10. Gerçek Kullanıcı Uygulaması (Gradio + Grad-CAM)", level=1)
    add_p(
        doc,
        "Eğitilen modellerin son kullanıcılar (çiftçiler, ziraat mühendisleri) tarafından doğrudan kullanılabilmesi için "
        "Gradio tabanlı etkileşimli bir web uygulaması geliştirilmiştir. Uygulama, model seçim kuralı doğrultusunda "
        "en yüksek doğrulama doğruluğuna sahip olan MobileNetV2 modelini (doğrulama %97,61, test %88,12, 224×224 giriş) "
        "yüklemekte; ayrıca istenirse tek bir yapılandırma parametresiyle en yüksek test doğruluğuna sahip "
        "cnn_optimized (%92,70) modeliyle de çalışabilmektedir.",
    )
    add_bullet(doc, "Kullanıcı yeni bir yaprak fotoğrafı yükler veya hazır test örneklerinden birini seçer.", "Giriş: ")
    add_bullet(doc, "Dört hastalık sınıfı için Türkçe adlarıyla birlikte tahmin olasılıkları ve güven skoru (%60 altında düşük güven uyarısıyla) gösterilir.", "Teşhis Çıktısı: ")
    add_bullet(doc, "Son konvolüsyonel katmandan hesaplanan Grad-CAM (Gradient-weighted Class Activation Mapping) ısı haritası orijinal görüntünün üzerine bindirilerek modelin karar verirken yaprağın hangi lezyon bölgelerine odaklandığı görselleştirilir.", "Açıklanabilir Yapay Zekâ (Grad-CAM): ")

    add_callout(
        doc,
        "[EKLENECEK GÖRSELLER – Gradio Uygulama Ekran Görüntüsü ve Grad-CAM Örnekleri]",
        "Colab çıktılarınızdan (proje_cikti/figures/gradcam_examples.png) ve Gradio web arayüzünden aldığınız 1–2 "
        "ekran görüntüsünü bu kutuyu silerek doğrudan buraya yapıştırabilirsiniz.",
        fill="FFF8E7",
        border="E68A3E",
    )

    # ------------------------------------------------------------------ 11. SONUÇ
    add_heading_styled(doc, "11. Sonuç ve Gelecek Çalışmalar", level=1)
    add_p(
        doc,
        "Bu çalışmada pirinç yaprak hastalıklarının otomatik sınıflandırılması için veri sızıntısından arındırılmış "
        "güvenilir bir deney düzeneği kurulmuş, özgün CNN ve 4 farklı Transfer Learning mimarisi sistematik olarak "
        "karşılaştırılmıştır. Ham veri setindeki artırılmış kopyaların görsel korelasyonla tespit edilip grup bazlı "
        "bölünmesi, literatürde bu veri setinde sıkça rastlanan yapay %99+ sonuçların önüne geçerek gerçek saha "
        "performansını yansıtan ölçüm yapılmasını sağlamıştır. Optuna ile optimize edilen 4 bloklu, 5×5 çekirdekli "
        "Özel CNN %92,70 test doğruluğu ve 0,9812 ROC AUC ile en yüksek genelleme başarımına ulaşmıştır.",
    )
    add_p(doc, "Gelecek çalışmalarda şu iyileştirmeler önerilmektedir:")
    add_bullet(doc, "Doğrulama varyansını azaltmak için 5-katlı StratifiedGroupKFold çapraz doğrulama ve topluluk (ensemble: cnn_optimized + EfficientNetB0) kullanımı.")
    add_bullet(doc, "Blast ve Brownspot sınıflarındaki ayrımı güçlendirmek için daha yüksek çözünürlükte (256×256) odaklanmış veri artırma veya dikkat (attention) mekanizmaları.")
    add_bullet(doc, "Mobil cihazlarda çevrimdışı tarla kullanımı için modelin TFLite / ONNX formatına dönüştürülüp nicemlenmesi (quantization).")

    # ------------------------------------------------------------------ 12. KAYNAKLAR
    add_heading_styled(doc, "12. Kaynaklar", level=1)
    refs = [
        "1. Sethy, P. K., Barpanda, N. K., Rath, A. K., & Behera, S. K. (2020). Deep feature based rice leaf disease identification using support vector machine. Computers and Electronics in Agriculture, 175, 105527. (Rice Leaf Disease Dataset)",
        "2. Chollet, F., et al. (2015–2025). Keras & Keras Applications. https://keras.io/api/applications/",
        "3. Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. KDD 2019.",
        "4. Tan, M., & Le, Q. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML 2019.",
        "5. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition (ResNet). CVPR 2016.",
        "6. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR 2018.",
        "7. Huang, G., Liu, Z., Van Der Maaten, L., & Weinberger, K. Q. (2017). Densely Connected Convolutional Networks (DenseNet). CVPR 2017.",
        "8. Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV 2017.",
    ]
    for ref in refs:
        add_p(doc, ref, space_after=3, align=WD_ALIGN_PARAGRAPH.LEFT)

    doc.save(str(OUT_DOCX))
    print(f"Word raporu oluşturuldu: {OUT_DOCX} ({OUT_DOCX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    generate_all_figures()
    build_report()
