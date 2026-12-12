"""
Sızıntısız (leak-free), grup-farkındalıklı, stratified %70/%10/%20 veri bölme.

Problem: Veri seti zaten artırılmış durumda; aynı orijinal fotoğrafın döndürülmüş /
çevrilmiş kopyaları farklı dosya adlarıyla bulunuyor (ör. BLAST1_001 ~ BLAST2_001).
Rastgele bölme, aynı yaprağın hem eğitim hem testte yer almasına yol açar.

Çözüm:
 1. Her görüntü 16x16 gri tonlamalıya küçültülüp z-normalize edilir.
 2. 8 dihedral (D4) dönüşüm (4 döndürme x yansıma) üretilir.
 3. Aynı sınıf içinde, bir görüntünün herhangi bir D4 varyantıyla korelasyonu
    eşik değerinin üzerindeki görüntüler aynı gruba bağlanır (union-find).
 4. Gruplar StratifiedGroupKFold ile bölünür: önce test (%20), sonra kalan
    kısımdan validation (%10 toplamın).
 5. Sızıntı kontrolü: alt kümeler arasında ortak grup ve yakın-kopya olmamalı.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CLASS_NAMES, METRIC_DIR, RAW_DIR, SEED, SPLIT_DIR  # noqa: E402

THUMB = 16
CORR_THRESHOLD = 0.95


def thumb(path: Path) -> np.ndarray:
    im = Image.open(path).convert("L").resize((THUMB, THUMB), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32)
    return (a - a.mean()) / (a.std() + 1e-6)


def d4(a: np.ndarray):
    for k in range(4):
        r = np.rot90(a, k)
        yield r
        yield r[:, ::-1]


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def build_index() -> pd.DataFrame:
    rows = []
    for label, cls in enumerate(CLASS_NAMES):
        for p in sorted((RAW_DIR / cls).iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                rows.append({"path": str(p.relative_to(RAW_DIR.parent)).replace("\\", "/"),
                             "class_name": cls, "label": label})
    return pd.DataFrame(rows)


def assign_groups(df: pd.DataFrame) -> pd.DataFrame:
    root = RAW_DIR.parent
    df = df.copy()
    df["group"] = -1
    next_gid = 0
    for cls in CLASS_NAMES:
        idx = df.index[df.class_name == cls].to_numpy()
        base = np.stack([thumb(root / df.at[i, "path"]).ravel() for i in idx])  # (n, 256)
        variants = np.stack([np.stack([v.ravel() for v in d4(b.reshape(THUMB, THUMB))])
                             for b in base])                                      # (n, 8, 256)
        n = len(idx)
        D = THUMB * THUMB
        # korelasyon = z-normalize vektörlerin iç çarpımı / D
        corr = np.einsum("id,jkd->ijk", base, variants) / D  # (n, n, 8)
        best = corr.max(axis=2)
        np.fill_diagonal(best, 0)
        uf = UnionFind(n)
        ii, jj = np.where(np.triu(best, 1) > CORR_THRESHOLD)
        for a, b in zip(ii, jj):
            uf.union(a, b)
        roots = {}
        for k in range(n):
            r = uf.find(k)
            if r not in roots:
                roots[r] = next_gid
                next_gid += 1
            df.at[idx[k], "group"] = roots[r]
        print(f"{cls:16s} görüntü={n:5d}  benzersiz grup={len(roots):4d}")
    return df


def stratified_group_split(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # 1) test: 5 katlı -> 1 kat = %20
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    trval_idx, test_idx = next(sgkf.split(df, df.label, df.group))
    df.loc[df.index[test_idx], "split"] = "test"
    trval = df.iloc[trval_idx]
    # 2) val: kalan %80'in 1/8'i = toplamın %10'u
    sgkf2 = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=SEED)
    tr_idx, val_idx = next(sgkf2.split(trval, trval.label, trval.group))
    df.loc[trval.index[val_idx], "split"] = "val"
    df.loc[trval.index[tr_idx], "split"] = "train"
    return df


def leakage_check(df: pd.DataFrame) -> dict:
    g = {s: set(df.loc[df.split == s, "group"]) for s in ("train", "val", "test")}
    return {
        "train_val_common_groups": len(g["train"] & g["val"]),
        "train_test_common_groups": len(g["train"] & g["test"]),
        "val_test_common_groups": len(g["val"] & g["test"]),
    }


def main():
    df = build_index()
    print(f"Toplam görüntü: {len(df)}")
    df = assign_groups(df)
    df = stratified_group_split(df)

    for s in ("train", "val", "test"):
        df[df.split == s].to_csv(SPLIT_DIR / f"{s}.csv", index=False)
    df.to_csv(SPLIT_DIR / "all_with_groups.csv", index=False)

    counts = pd.crosstab(df.class_name, df.split)[["train", "val", "test"]]
    counts.loc["TOPLAM"] = counts.sum()
    ratios = (counts.div(counts.sum(axis=1), axis=0) * 100).round(1)
    groups = df.groupby("class_name").group.nunique()
    leak = leakage_check(df)

    print("\nGörüntü sayıları:\n", counts)
    print("\nOranlar (%):\n", ratios)
    print("\nSızıntı kontrolü:", leak)
    assert all(v == 0 for v in leak.values()), "SIZINTI TESPİT EDİLDİ!"

    summary = {
        "total_images": int(len(df)),
        "unique_groups_per_class": groups.to_dict(),
        "counts": counts.to_dict(),
        "ratios_percent": ratios.to_dict(),
        "leakage_check": leak,
        "corr_threshold": CORR_THRESHOLD,
        "seed": SEED,
    }
    (METRIC_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                                   encoding="utf-8")
    print("\nKaydedildi:", SPLIT_DIR)


if __name__ == "__main__":
    main()
