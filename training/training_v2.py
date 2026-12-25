"""
Training & evaluasi untuk dataset versi 2 (merged_v2/).

  Tuning  Grid search kecil learning rate untuk IndoBERT dan IndoBERT + BiLSTM (ruang & cara sama),
          dipilih dari data validasi, lalu dipakai di E1 dan E2
  E1  Perbandingan model: panjang teks, TF-IDF + LogReg, TF-IDF + SVM, IndoBERT, IndoBERT + BiLSTM
      -> dinilai di test biasa DAN di uji_klaim.csv (hasil utama)
  E2  Uji lintas sumber: satu sumber (beserta teks mirip dari sumber lain) dikeluarkan dari
      train & val, lalu dijadikan data uji

Setiap model transformer dilatih dengan beberapa seed; tabel berisi rata-rata dan simpangan baku.
Epoch terbaik dan C dipilih dari data validasi saja. Label: 1 = valid, 0 = hoaks.

Jalankan di server:
    python training/training_v2.py --cek          # uji cepat, pastikan semua jalan
    tmux new -s hoaks_v2
    python -u training/training_v2.py 2>&1 | tee training/hasil_training/log_v2.txt

Kalau terputus, jalankan perintah yang sama: bagian yang sudah selesai dilewati. Bila dataset atau
pengaturan berubah, bagian itu otomatis dilatih ulang.

Hasil: training/hasil_training/v2/
    tuning_lr.csv, ringkasan_e1.csv, ringkasan_e2.csv, akurasi_per_sumber.csv, selisih_model.csv
    run/*.json, prediksi/*.csv, indobert.pt, indobert_bilstm.pt (seed pertama)
    grafik/*.png (dibuat grafik_v2.py, bisa dijalankan ulang tanpa training)
"""
import argparse
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# tanpa ini, transformers 5.x menghubungi Hugging Face tiap ganti mode train/eval di GPU: lambat, lalu error 429
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, log_loss, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from eksperimen_e2_e4_e5 import IndoBERTBiLSTM, predict_proba, set_seed

BASE = Path(__file__).resolve().parent
MODEL_NAME = os.environ.get("HOAKS_MODEL", "indobenchmark/indobert-base-p1")
# batch, hidden, dropout = konfigurasi terpilih E3 (Progress 6); lr_bert diganti hasil tuning di bawah
HP = {"max_len": 256, "epochs": 5, "patience": 2, "lr_bert": 2e-5, "lr_head": 1e-3, "warmup": 0.1,
      "batch_size": 32, "dropout": 0.1, "lstm_hidden": 256}
TUNING = {"lr_bert": [1e-5, 2e-5, 3e-5], "epochs": 2, "maks_latih": 12_000}
SUMBER_E2 = ["political_hoax_local", "linkgish_turnbackhoax", "idnhoaxcorpus_twitter", "hoaxnews_irfanqs"]
METRIK = ["macro_f1", "accuracy", "recall_valid", "recall_hoaks", "precision_hoaks", "f1_hoaks", "mcc",
          "pr_auc_hoaks", "roc_auc"]


# ---------------------------------------------------------------- metrik
def hitung_metrik(y, pred, skor):
    """skor: makin besar makin valid."""
    return {
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "accuracy": accuracy_score(y, pred),
        "recall_valid": recall_score(y, pred, pos_label=1, zero_division=0),
        "recall_hoaks": recall_score(y, pred, pos_label=0, zero_division=0),
        "precision_hoaks": precision_score(y, pred, pos_label=0, zero_division=0),
        "f1_hoaks": f1_score(y, pred, pos_label=0, zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "pr_auc_hoaks": average_precision_score(1 - y, -skor),
        "roc_auc": roc_auc_score(y, skor),
    }


def baris_mayoritas(y):
    pred = np.full(len(y), int(np.mean(y) >= 0.5))
    return {**hitung_metrik(y, pred, np.zeros(len(y))), "jumlah_uji": len(y), "seed": 1}


def selang_bootstrap(y, daftar_pred, n=1000):
    """Selang kepercayaan 95% macro-F1 (rata-rata antar-seed) dengan mengambil ulang sampel uji."""
    rng, hasil = np.random.default_rng(0), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        hasil.append(np.mean([f1_score(y[i], p[i], average="macro", zero_division=0) for p in daftar_pred]))
    return np.percentile(hasil, [2.5, 97.5])


# ---------------------------------------------------------------- model klasik
def fitur_panjang(teks):
    return np.log1p(teks.str.split().str.len().to_numpy()).reshape(-1, 1)


def latih_panjang(tr, va):
    m = LogisticRegression(class_weight="balanced").fit(fitur_panjang(tr.text), tr.label)
    return lambda t: m.decision_function(fitur_panjang(t)), {}


def latih_tfidf(buat_model, daftar_c):
    def _latih(tr, va):
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=300_000)
        X, Xv = v.fit_transform(tr.text), v.transform(va.text)
        kandidat = [(c, buat_model(c).fit(X, tr.label)) for c in daftar_c]
        f1, c, m = max(((f1_score(va.label, m.predict(Xv), average="macro"), c, m) for c, m in kandidat),
                       key=lambda x: x[0])
        return lambda t: m.decision_function(v.transform(t)), {"C": c, "val_macro_f1": f1}
    return _latih


KLASIK = {
    "Panjang teks": latih_panjang,
    "TF-IDF + LogReg": latih_tfidf(lambda c: LogisticRegression(C=c, max_iter=3000, class_weight="balanced"), [0.5, 2, 8]),
    "TF-IDF + SVM": latih_tfidf(lambda c: LinearSVC(C=c, class_weight="balanced"), [0.1, 0.5, 2]),
}


# ---------------------------------------------------------------- model transformer
class IndoBERTClassifier(nn.Module):
    def __init__(self, model_name, dropout=0.1):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.bert.config.hidden_size, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        return self.head(self.drop(out.last_hidden_state[:, 0]))


TRANSFORMER = {
    "IndoBERT": ("indobert", lambda hp: IndoBERTClassifier(MODEL_NAME, hp["dropout"])),
    "IndoBERT + BiLSTM": ("indobert_bilstm", lambda hp: IndoBERTBiLSTM(MODEL_NAME, hp["lstm_hidden"], hp["dropout"])),
}


class Pelatih:
    def __init__(self, hp):
        self.max_len = hp["max_len"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.amp = self.device.type == "cuda"
        self.tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        bebas = torch.cuda.mem_get_info(0)[0] / 1e9 if self.amp else 0
        otomatis = 32 if bebas >= 14 else 16 if bebas >= 7 else 8
        self.micro = min(hp["batch_size"], int(os.environ.get("MAX_MICRO_BATCH", otomatis)))
        self.accum = math.ceil(hp["batch_size"] / self.micro)
        nama = torch.cuda.get_device_name(0) if self.amp else "CPU (sangat lambat untuk training penuh)"
        print(f"Perangkat: {nama} | micro batch {self.micro} x akumulasi {self.accum}")

    def loader(self, df, latih=False, seed=0):
        enc = self.tok(df.text.tolist(), truncation=True, max_length=self.max_len)
        data = [{**{k: enc[k][i] for k in enc}, "labels": int(y)} for i, y in enumerate(df.label)]
        return DataLoader(data, batch_size=self.micro if latih else self.micro * 2, shuffle=latih,
                          generator=torch.Generator().manual_seed(seed),
                          collate_fn=lambda b: dict(self.tok.pad(b, return_tensors="pt")))

    def skor(self, model, loader):
        return predict_proba(model, loader, self.device, self.amp)[1]

    def latih(self, buat, hp, tr, va, seed, tag):
        set_seed(seed)
        model = buat(hp).to(self.device)
        dl, dl_val, y_val = self.loader(tr, True, seed), self.loader(va), va.label.to_numpy()
        id_bert = {id(p) for p in model.bert.parameters()}
        opt = torch.optim.AdamW([
            {"params": list(model.bert.parameters()), "lr": hp["lr_bert"]},
            {"params": [p for p in model.parameters() if id(p) not in id_bert], "lr": hp["lr_head"]},
        ], weight_decay=0.01)
        total = math.ceil(len(dl) / self.accum) * hp["epochs"]
        jadwal = get_linear_schedule_with_warmup(opt, int(hp["warmup"] * total), total)
        scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        n = tr.label.value_counts()
        bobot = torch.tensor([len(tr) / (2 * n[0]), len(tr) / (2 * n[1])], dtype=torch.float, device=self.device)
        rugi = nn.CrossEntropyLoss(weight=bobot)

        terbaik, state, buruk, riwayat = -1.0, None, 0, []
        for ep in range(1, hp["epochs"] + 1):
            model.train()
            t0, jumlah = time.time(), 0.0
            opt.zero_grad()
            for langkah, b in enumerate(dl, 1):
                b = {k: v.to(self.device) for k, v in b.items()}
                y = b.pop("labels")
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.amp):
                    logit = model(**b)
                loss = rugi(logit.float(), y) / self.accum
                scaler.scale(loss).backward()
                jumlah += loss.detach().item() * self.accum
                if langkah % self.accum == 0 or langkah == len(dl):
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    skala = scaler.get_scale()
                    scaler.step(opt)
                    scaler.update()
                    if scaler.get_scale() >= skala:  # langkah tidak dibatalkan karena overflow
                        jadwal.step()
                    opt.zero_grad()
                if langkah % 500 == 0:
                    lama = time.time() - t0
                    print(f"  [{tag}] epoch {ep} {langkah}/{len(dl)} loss {jumlah / langkah:.4f} | "
                          f"sisa epoch ~{lama / langkah * (len(dl) - langkah) / 60:.1f} mnt")
            p_val = self.skor(model, dl_val)
            f1 = f1_score(y_val, p_val >= 0.5, average="macro")
            rugi_val = log_loss(y_val, p_val, sample_weight=bobot.cpu().numpy()[y_val])  # bobot kelas = loss latih
            riwayat.append({"epoch": ep, "loss": jumlah / len(dl), "val_loss": rugi_val, "val_macro_f1": f1})
            print(f"  [{tag}] epoch {ep}: loss {jumlah / len(dl):.4f} val_loss {rugi_val:.4f} val_macro_f1 {f1:.4f} "
                  f"({(time.time() - t0) / 60:.1f} mnt)")
            if f1 > terbaik:
                terbaik, buruk = f1, 0
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                buruk += 1
                if buruk >= hp["patience"]:
                    break
        model.load_state_dict(state)
        return model, riwayat


# ---------------------------------------------------------------- pelaksana (dengan lanjut otomatis)
class Eksperimen:
    def __init__(self, out, hp, sidik):
        self.out, self.hp, self.sidik, self._pelatih = out, hp, sidik, None
        self.lr = {}  # {model: lr_bert hasil tuning}
        for d in ("run", "prediksi"):
            (out / d).mkdir(parents=True, exist_ok=True)

    @property
    def pelatih(self):
        if self._pelatih is None:
            self._pelatih = Pelatih(self.hp)
        return self._pelatih

    def jalankan(self, nama, model, seed, tr, va, uji, simpan_ckpt=False, **ganti_hp):
        """uji: {nama_data: DataFrame}. Mengembalikan {nama_data: metrik}."""
        klasik = model in KLASIK
        hp = {**self.hp, "lr_bert": self.lr.get(model, self.hp["lr_bert"]), **ganti_hp}
        cfg = {"data": self.sidik, "model": model, "seed": seed, "n_latih": len(tr), "n_val": len(va),
               **({} if klasik else {"hp": hp, "model_name": MODEL_NAME})}
        kunci = "".join(c if c.isalnum() else "_" for c in f"{nama}__{model}__{seed}")
        berkas = self.out / "run" / f"{kunci}.json"
        ckpt = self.out / f"{TRANSFORMER[model][0]}.pt" if simpan_ckpt and not klasik else None
        if berkas.exists() and (ckpt is None or ckpt.exists()):
            lama = json.loads(berkas.read_text(encoding="utf-8"))
            if lama["cfg"] == cfg:
                print(f"[LEWATI] {nama} | {model} | seed {seed}")
                return lama["hasil"]

        print(f"\n===== {nama} | {model} | seed {seed} | train {len(tr)} val {len(va)} =====")
        t0 = time.time()
        if klasik:
            f, info = KLASIK[model](tr, va)
            skor, batas = {k: np.asarray(f(d.text)) for k, d in uji.items()}, 0.0
        else:
            net, riwayat = self.pelatih.latih(TRANSFORMER[model][1], hp, tr, va, seed, f"{nama}/{model}/{seed}")
            info, batas = {"riwayat": riwayat}, 0.5
            skor = {k: self.pelatih.skor(net, self.pelatih.loader(d)) for k, d in uji.items()}
            if ckpt:
                torch.save(net.state_dict(), ckpt)
                ckpt.with_name(ckpt.stem + "_config.json").write_text(json.dumps(
                    {k: hp[k] for k in ("lr_bert", "lstm_hidden", "dropout", "max_len")}), encoding="utf-8")
            del net
            gc.collect()
            torch.cuda.empty_cache()

        hasil = {}
        for k, d in uji.items():
            y, pred = d.label.to_numpy(), (skor[k] >= batas).astype(int)
            hasil[k] = {m: float(v) for m, v in hitung_metrik(y, pred, skor[k]).items()}
            pd.DataFrame({"source": d.source.to_numpy(), "label": y, "prediksi": pred, "skor": skor[k]}).to_csv(
                self.out / "prediksi" / f"{kunci}__{k}.csv", index=False)
            print(f"  {k:10s} macro_f1 {hasil[k]['macro_f1']:.4f} | recall valid {hasil[k]['recall_valid']:.4f} | "
                  f"recall hoaks {hasil[k]['recall_hoaks']:.4f} | mcc {hasil[k]['mcc']:.4f}")
        sementara = berkas.with_suffix(".tmp")
        sementara.write_text(json.dumps({"cfg": cfg, "hasil": hasil, "info": info, "menit": (time.time() - t0) / 60},
                                        indent=1), encoding="utf-8")
        os.replace(sementara, berkas)
        return hasil

    def prediksi(self, nama, model, seed, data):
        kunci = "".join(c if c.isalnum() else "_" for c in f"{nama}__{model}__{seed}")
        return pd.read_csv(self.out / "prediksi" / f"{kunci}__{data}.csv")


def baris_ringkas(hasil_seed):
    d = pd.DataFrame(hasil_seed)[METRIK]
    sd = d.std(ddof=1) if len(d) > 1 else pd.Series(np.nan, index=METRIK)
    return {**d.mean().to_dict(), "macro_f1_sd": sd["macro_f1"], "recall_valid_sd": sd["recall_valid"], "seed": len(d)}


def simpan(baris, path):
    d = pd.DataFrame(baris).round(4)
    d.to_csv(path, index=False)
    print(f"\n--- {path.name} ---\n{d.to_string(index=False)}")


# ---------------------------------------------------------------- tuning, E1 & E2
def jalankan_tuning(ex, data, model, seed):
    tr, n = data["train"], TUNING["maks_latih"]
    if len(tr) > n:
        tr, _ = train_test_split(tr, train_size=n, stratify=tr.source + tr.label.astype(str), random_state=seed)
    baris = []
    for m in model:
        f1 = {}
        for lr in TUNING["lr_bert"]:
            h = ex.jalankan(f"tuning_lr{lr:g}", m, seed, tr, data["val"], {"val": data["val"]},
                            lr_bert=lr, epochs=min(TUNING["epochs"], ex.hp["epochs"]))["val"]
            f1[lr] = h["macro_f1"]
            p = ex.prediksi(f"tuning_lr{lr:g}", m, seed, "val")
            lo, hi = selang_bootstrap(p.label.to_numpy(), [p.prediksi.to_numpy()])
            baris.append({"model": m, "lr_bert": f"{lr:g}", **{f"val_{k}": h[k] for k in ("macro_f1", "recall_valid", "recall_hoaks")},
                          "ci_bawah": lo, "ci_atas": hi})
        ex.lr[m] = max(f1, key=f1.get)
        for b in baris[-len(f1):]:
            b["terpilih"] = "ya" if b["lr_bert"] == f"{ex.lr[m]:g}" else ""
    simpan(baris, ex.out / "tuning_lr.csv")


def jalankan_e1(ex, data, model, seeds):
    uji = {"test": data["test"], "uji_klaim": data["uji_klaim"]}
    baris, per_sumber, selisih = [], [], []
    for d, df in uji.items():
        baris.append({"data": d, "model": "Selalu tebak mayoritas", **baris_mayoritas(df.label.to_numpy())})
    for m in model:
        daftar_seed = seeds[:1] if m in KLASIK else seeds
        semua = [ex.jalankan("e1", m, s, data["train"], data["val"], uji, simpan_ckpt=s == seeds[0]) for s in daftar_seed]
        for d in uji:
            pred = [ex.prediksi("e1", m, s, d) for s in daftar_seed]
            lo, hi = selang_bootstrap(pred[0].label.to_numpy(), [p.prediksi.to_numpy() for p in pred])
            baris.append({"data": d, "model": m, "jumlah_uji": len(pred[0]), **baris_ringkas([h[d] for h in semua]),
                          "macro_f1_ci_bawah": lo, "macro_f1_ci_atas": hi})
            for src in pred[0].source.unique():
                q = [p[p.source == src] for p in pred]
                y = q[0].label
                per_sumber.append({
                    "data": d, "sumber": src, "model": m, "n": len(y), "persen_hoaks": 100 * (y == 0).mean(),
                    "akurasi": np.mean([(p.prediksi == p.label).mean() for p in q]),
                    "akurasi_mayoritas": max(y.mean(), 1 - y.mean()),
                    **{f"recall_{n}": np.mean([(p.prediksi[p.label == l] == l).mean() for p in q]) if (y == l).any() else np.nan
                       for l, n in ((1, "valid"), (0, "hoaks"))}})
    simpan(sorted(baris, key=lambda b: b["data"], reverse=True), ex.out / "ringkasan_e1.csv")
    simpan(per_sumber, ex.out / "akurasi_per_sumber.csv")

    if all(m in model for m in TRANSFORMER):  # apakah BiLSTM menambah sesuatu? dibandingkan per seed
        for d in uji:
            for s in seeds:
                a, b = (ex.prediksi("e1", m, s, d) for m in ("IndoBERT + BiLSTM", "IndoBERT"))
                f = [f1_score(p.label, p.prediksi, average="macro") for p in (a, b)]
                selisih.append({"data": d, "seed": s, "bilstm": f[0], "indobert": f[1], "selisih_macro_f1": f[0] - f[1]})
        simpan(selisih, ex.out / "selisih_model.csv")


def jalankan_e2(ex, data, model, seeds):
    semua_data = pd.concat([data[k] for k in ("train", "val", "test")])
    baris = []
    for src in [s for s in SUMBER_E2 if s in set(semua_data.source)]:
        # val hanya berisi sumber yang juga dilatih; sumber uji tidak pernah dilihat saat memilih epoch
        # teks sumber lain yang mirip dengan data uji (grup sama) ikut dibuang supaya tidak bocor
        uji = {"lintas": semua_data[semua_data.source == src]}
        grup_uji = set(uji["lintas"].grup)
        tr, va = (data[k][(data[k].source != src) & ~data[k].grup.isin(grup_uji)] for k in ("train", "val"))
        baris.append({"sumber_uji": src, "model": "Selalu tebak mayoritas", **baris_mayoritas(uji["lintas"].label.to_numpy())})
        for m in [m for m in model if m in ("TF-IDF + SVM", "IndoBERT", "IndoBERT + BiLSTM")]:
            daftar_seed = seeds[:1] if m in KLASIK else seeds
            hasil = [ex.jalankan(f"e2_{src}", m, s, tr, va, uji)["lintas"] for s in daftar_seed]
            baris.append({"sumber_uji": src, "model": m, "jumlah_uji": len(uji["lintas"]), **baris_ringkas(hasil)})
    simpan(baris, ex.out / "ringkasan_e2.csv")


def main():
    ap = argparse.ArgumentParser(description="Training & evaluasi dataset versi 2")
    ap.add_argument("--data", type=Path, default=BASE.parent / "Dataset Certan Fake News" / "merged_v2")
    ap.add_argument("--out", type=Path, default=BASE / "hasil_training" / "v2")
    ap.add_argument("--eksperimen", nargs="+", choices=["e1", "e2"], default=["e1", "e2"])
    ap.add_argument("--seed", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--model-e1", nargs="+", choices=[*KLASIK, *TRANSFORMER], default=[*KLASIK, *TRANSFORMER])
    ap.add_argument("--model-e2", nargs="+", choices=["TF-IDF + SVM", *TRANSFORMER], default=["TF-IDF + SVM", "IndoBERT"])
    ap.add_argument("--cek", action="store_true", help="uji cepat: data sedikit, 1 epoch, 2 seed, hasil di v2/cek")
    a = ap.parse_args()

    berkas = {k: a.data / f"{k}.csv" for k in ("train", "val", "test", "uji_klaim")}
    hilang = [str(p) for p in berkas.values() if not p.exists()]
    if hilang:
        raise SystemExit("Data tidak ditemukan:\n  " + "\n  ".join(hilang) +
                         "\nBuat dengan: python training/gabung_dataset_v2.py, atau salin folder merged_v2/ ke server.")
    data = {k: pd.read_csv(p) for k, p in berkas.items()}
    sidik = hashlib.md5(b"".join(p.read_bytes() for p in berkas.values())).hexdigest()
    hp, out, seeds = dict(HP), a.out, a.seed
    if a.cek:
        hp["epochs"], out, seeds = 1, out / "cek", a.seed[:2]
        data = {k: d.groupby("label").sample(min(120 if k == "train" else 60, d.label.value_counts().min()), random_state=0)
                if k == "uji_klaim" else d.groupby(["source", "label"]).head(12 if k == "train" else 4)
                for k, d in data.items()}
        sidik += "-cek"
    print({k: len(d) for k, d in data.items()}, "| seed", seeds, "| hasil:", out)

    ex = Eksperimen(out, hp, sidik)
    dipakai = (a.model_e1 if "e1" in a.eksperimen else []) + (a.model_e2 if "e2" in a.eksperimen else [])
    if perlu_tuning := [m for m in TRANSFORMER if m in dipakai]:
        jalankan_tuning(ex, data, perlu_tuning, seeds[0])
    if "e1" in a.eksperimen:
        jalankan_e1(ex, data, a.model_e1, seeds)
    if "e2" in a.eksperimen:
        jalankan_e2(ex, data, a.model_e2, seeds)
    try:
        from grafik_v2 import buat_semua
        buat_semua(out)
    except Exception as e:  # hasil training sudah tersimpan, jadi jangan sampai gagal karena gambar
        print(f"\n[PERINGATAN] Grafik gagal dibuat ({type(e).__name__}: {e}). Hasil training aman; "
              f"coba lagi dengan: python training/grafik_v2.py --hasil \"{out}\"")
    print("\nSELESAI. Hasil utama: baris data = uji_klaim di ringkasan_e1.csv, dan ringkasan_e2.csv")


if __name__ == "__main__":
    main()
