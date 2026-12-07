"""
Membuat dataset versi teks mentah (tanpa penghapusan penanda sumber/fact-check)
khusus untuk eksperimen ablasi E5 (A4 di Tabel 5 Progress 6).
Menggunakan 7 loader yang sama dengan gabung_dataset.py, label 1=valid, 0=hoaks, split 80/10/10, seed=42.
"""
import re
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gabung_dataset as gd

OUT_RAW = gd.ROOT / "merged_raw"


def minimal_clean(t: str) -> str:
    return re.sub(r"\s+", " ", str(t)).strip()


def main():
    loaders = [
        gd.load_satria_data, gd.load_idnhoaxcorpus, gd.load_irfanqs, gd.load_political_local,
        gd.load_linkgish, gd.load_azis, gd.load_komdigi, gd.load_mafindo,
    ]
    df = pd.concat([f() for f in loaders], ignore_index=True)
    df["label"] = df["label"].astype(int)
    df["raw_text"] = df["text"].fillna("").map(minimal_clean)
    df["clean_text"] = df["text"].fillna("").map(gd.clean)

    # Pakai filter panjang, bahasa, dan deduplikasi identik dengan dataset bersih agar jumlah & komposisi fair
    df = df[df["clean_text"].str.split().str.len() >= 5]
    df = df[df["clean_text"].map(gd.is_indonesian)]
    df["key"] = df["clean_text"].str.replace(r"[^a-z0-9]", "", regex=True).str[:300]
    conflict = df.groupby("key")["label"].nunique()
    conflict = conflict[conflict > 1].index
    df = df[~df["key"].isin(conflict)].drop_duplicates("key")
    df = df.drop(columns=["key", "text", "clean_text"]).rename(columns={"raw_text": "text"})
    df = df.sample(frac=1, random_state=gd.SEED).reset_index(drop=True)

    df["_r"] = df.groupby(["label", "source"]).cumcount() / df.groupby(["label", "source"])["label"].transform("size")
    splits = {"train": df[df._r < 0.8], "val": df[(df._r >= 0.8) & (df._r < 0.9)], "test": df[df._r >= 0.9]}
    OUT_RAW.mkdir(exist_ok=True)
    for k, v in splits.items():
        v.drop(columns="_r").to_csv(OUT_RAW / f"{k}.csv", index=False)
    print(f"RAW split selesai: total={len(df)} | " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))


if __name__ == "__main__":
    main()
