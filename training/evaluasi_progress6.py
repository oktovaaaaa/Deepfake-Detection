"""
Skrip Evaluasi & Analisis Progress 6 (tanpa training ulang model Transformer):
- Tabel 6: Rincian Confusion Matrix (TP, FP, FN, TN, kelas positif = hoaks) + MCC, PR-AUC, Uji McNemar
- Tabel 8 & 9: Ekspor semua prediksi salah IndoBERT-BiLSTM (salah_prediksi.csv) + kategori kesalahan otomatis
- Gambar 3 & Tabel 10: Interpretasi model (top-10 token koefisien TF-IDF+SVM & atribusi gradien x embedding IndoBERT-BiLSTM)
- Tabel 11: Pengukuran efisiensi (parameter, ukuran MB, waktu latih, latensi GPU & CPU ms/teks, throughput GPU)

Jalankan di server:
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python -u training/evaluasi_progress6.py
"""
import gc
import json
import os
import pickle
import re
import time
from collections import defaultdict

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import chi2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "..", "Dataset Certan Fake News", "merged")
OUT_DIR = os.path.join(BASE, "hasil_training")
MODEL_NAME = "indobenchmark/indobert-base-p1"
SEED = 42
MAX_LEN = 256
VAL_BATCH = 16


class TextDataset(Dataset):
    def __init__(self, df):
        self.texts = df.text.astype(str).tolist()
        self.labels = df.label.astype(int).tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i], self.labels[i]


class IndoBERTClassifier(nn.Module):
    def __init__(self, model_name, dropout=0.1):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.bert.config.hidden_size, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        return self.head(self.drop(out.last_hidden_state[:, 0]))


class IndoBERTBiLSTM(nn.Module):
    def __init__(self, model_name, lstm_hidden=256, dropout=0.3):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.lstm = nn.LSTM(self.bert.config.hidden_size, lstm_hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(lstm_hidden * 4, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None, inputs_embeds=None):
        if inputs_embeds is not None:
            seq = self.bert(inputs_embeds=inputs_embeds, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state
        else:
            seq = self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state
        packed = nn.utils.rnn.pack_padded_sequence(
            seq, attention_mask.sum(1).cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=seq.size(1))
        out = out.float()
        mask = attention_mask.unsqueeze(-1).float()
        mean_pool = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        max_pool = out.masked_fill(mask == 0, -1e4).max(1).values
        return self.head(self.drop(torch.cat([mean_pool, max_pool], dim=1)))


def mcnemar_test(y_true, pred_a, pred_b):
    ca = (pred_a == y_true)
    cb = (pred_b == y_true)
    n01 = int((~ca & cb).sum())
    n10 = int((ca & ~cb).sum())
    if n01 + n10 == 0:
        return {"n01": 0, "n10": 0, "stat": 0.0, "p_value": 1.0}
    stat = ((abs(n01 - n10) - 1) ** 2) / (n01 + n10)
    pval = float(chi2.sf(stat, df=1))
    return {"n01": n01, "n10": n10, "stat": round(stat, 4), "p_value": round(pval, 6)}


def cm_hoaks_dict(y_true, y_pred):
    # Positif = hoaks (0), Negatif = valid (1)
    tp = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 1) & (y_pred == 0)).sum())
    fn = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 1) & (y_pred == 1)).sum())
    return {"TP_hoaks": tp, "FP_valid_dikira_hoaks": fp, "FN_hoaks_lolos": fn, "TN_valid": tn}


def categorize_error(text, source, label_asli, prob_valid):
    t = str(text)
    n_words = len(t.split())
    if n_words <= 15:
        return "Teks sangat pendek / minim konteks"
    if re.search(r"(penjelasan|klarifikasi|arsip|akun facebook|tautan|benarkah|cek fakta|baca juga|scroll to)", t, re.I):
        return "Sisa penanda sumber / fact-check yang belum terhapus"
    if re.search(r"(viralkan|sebarkan|terbongkar|gempar|mengejutkan|heboh|astaghfirullah|subhanallah|awas|hati-hati|!)", t, re.I):
        return "Judul clickbait atau sensasional"
    if re.search(r"(opini|satire|parodi|humor|lucu|kata |ujar |menurut |\"|\')", t, re.I):
        return "Satire, opini, atau kutipan"
    if (label_asli == 0 and prob_valid > 0.90) or (label_asli == 1 and prob_valid < 0.10):
        return "Label tampak tidak konsisten (label noise)"
    return "Lainnya (konteks faktual / bahasa ambigu)"


@torch.no_grad()
def infer_torch(model, loader, device, use_amp):
    model.eval()
    probs, labels = [], []
    for b in loader:
        labels.append(b.pop("labels"))
        batch = {k: v.to(device) for k, v in b.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(**batch)
        probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu())
    return torch.cat(labels).numpy(), torch.cat(probs).numpy()


def benchmark_torch(model, tokenizer, texts, device, batch_size=16, warmup=3, runs=10):
    enc = tokenizer(texts, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
    n = len(texts)
    model.eval()
    is_cuda = device.type == "cuda"
    with torch.no_grad():
        for _ in range(warmup):
            for i in range(0, n, batch_size):
                b = {k: v[i:i + batch_size].to(device) for k, v in enc.items()}
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=is_cuda):
                    _ = model(**b)
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            for i in range(0, n, batch_size):
                b = {k: v[i:i + batch_size].to(device) for k, v in enc.items()}
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=is_cuda):
                    _ = model(**b)
        if is_cuda:
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - t0) / runs
    return (elapsed / n) * 1000.0, n / elapsed


def token_attributions(model, tokenizer, text, target_class, device):
    """Grad x Input Embedding attribution (metode atribusi token cepat & setara saliency untuk teks)."""
    model.eval()
    enc = tokenizer(text, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    token_type_ids = enc.get("token_type_ids")
    if token_type_ids is not None:
        token_type_ids = token_type_ids.to(device)

    emb_layer = model.bert.embeddings.word_embeddings
    embeds = emb_layer(input_ids).detach().clone().requires_grad_(True)
    model.zero_grad()
    # CuDNN LSTM backward requires train mode or disabled cudnn; disable cudnn briefly for clean grad in eval mode
    with torch.backends.cudnn.flags(enabled=False):
        logits = model(input_ids=None, attention_mask=attention_mask, token_type_ids=token_type_ids, inputs_embeds=embeds)
        score = logits[0, target_class]
        score.backward()

    # L2 norm of (grad * embed) per token
    attr = (embeds.grad * embeds).sum(dim=-1).abs().squeeze(0).detach().cpu().numpy()
    toks = tokenizer.convert_ids_to_tokens(input_ids.squeeze(0).cpu().tolist())
    # Gabungkan subword ## menjadi kata utuh dan buang [CLS]/[SEP]
    words, scores = [], []
    for tok, sc in zip(toks, attr):
        if tok in ("[CLS]", "[SEP]", "[PAD]"):
            continue
        if tok.startswith("##") and words:
            words[-1] += tok[2:]
            scores[-1] += float(sc)
        else:
            words.append(tok)
            scores.append(float(sc))
    arr = np.array(scores, dtype=float)
    if arr.max() > 0:
        arr = arr / arr.max()
    return words, arr


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Device: {device}")

    train_df = pd.read_csv(f"{DATA_DIR}/train.csv")
    test_df = pd.read_csv(f"{DATA_DIR}/test.csv")
    y_true = test_df.label.astype(int).values

    # 1. TF-IDF + SVM (C=2, sama dengan training_deteksi_hoaks.py)
    t0 = time.perf_counter()
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=300_000)
    X_train = tfidf.fit_transform(train_df.text.astype(str))
    svm = LinearSVC(C=2).fit(X_train, train_df.label.astype(int))
    svm_train_sec = time.perf_counter() - t0

    X_test = tfidf.transform(test_df.text.astype(str))
    svm_pred = svm.predict(X_test)
    svm_score = svm.decision_function(X_test)
    svm_size_mb = (len(pickle.dumps(tfidf)) + len(pickle.dumps(svm))) / (1024 * 1024)
    svm_params = int(svm.coef_.size + svm.intercept_.size)

    # Benchmark CPU TF-IDF + SVM
    bench_texts = test_df.text.astype(str).iloc[:200].tolist()
    for _ in range(3):
        _ = svm.predict(tfidf.transform(bench_texts))
    t0 = time.perf_counter()
    for _ in range(10):
        _ = svm.predict(tfidf.transform(bench_texts))
    svm_cpu_ms = ((time.perf_counter() - t0) / 10 / len(bench_texts)) * 1000.0

    # Top-10 kata koefisien TF-IDF + SVM (positif = valid=1, negatif = hoaks=0)
    feat_names = np.array(tfidf.get_feature_names_out())
    coef = svm.coef_[0]
    svm_top_valid = feat_names[np.argsort(coef)[-10:][::-1]].tolist()
    svm_top_hoaks = feat_names[np.argsort(coef)[:10]].tolist()

    del X_train, X_test, tfidf, svm
    gc.collect()

    # 2. IndoBERT & IndoBERT + BiLSTM inferensi dari checkpoint tersimpan
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def collate(batch):
        texts, labels = zip(*batch)
        enc = tokenizer(list(texts), truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(labels)
        return enc

    test_loader = DataLoader(TextDataset(test_df), batch_size=VAL_BATCH, collate_fn=collate)

    # IndoBERT
    bert_model = IndoBERTClassifier(MODEL_NAME).to(device)
    bert_ckpt = f"{OUT_DIR}/indobert.pt"
    bert_model.load_state_dict(torch.load(bert_ckpt, map_location=device))
    _, bert_prob = infer_torch(bert_model, test_loader, device, use_amp)
    bert_pred = (bert_prob >= 0.5).astype(int)
    bert_params = sum(p.numel() for p in bert_model.parameters())
    bert_size_mb = os.path.getsize(bert_ckpt) / (1024 * 1024)
    bert_gpu_ms, bert_gpu_tps = benchmark_torch(bert_model, tokenizer, bench_texts[:128], device, batch_size=16, warmup=3, runs=10)
    bert_model_cpu = bert_model.to("cpu")
    bert_cpu_ms, _ = benchmark_torch(bert_model_cpu, tokenizer, bench_texts[:32], torch.device("cpu"), batch_size=8, warmup=1, runs=3)
    del bert_model, bert_model_cpu
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()

    # IndoBERT + BiLSTM
    bilstm_cfg = json.load(open(f"{OUT_DIR}/indobert_bilstm_config.json"))
    bilstm_model = IndoBERTBiLSTM(
        MODEL_NAME, lstm_hidden=bilstm_cfg.get("lstm_hidden", 256), dropout=bilstm_cfg.get("dropout", 0.1)
    ).to(device)
    bilstm_ckpt = f"{OUT_DIR}/indobert_bilstm.pt"
    bilstm_model.load_state_dict(torch.load(bilstm_ckpt, map_location=device))
    _, bilstm_prob = infer_torch(bilstm_model, test_loader, device, use_amp)
    bilstm_pred = (bilstm_prob >= 0.5).astype(int)
    bilstm_params = sum(p.numel() for p in bilstm_model.parameters())
    bilstm_size_mb = os.path.getsize(bilstm_ckpt) / (1024 * 1024)
    bilstm_gpu_ms, bilstm_gpu_tps = benchmark_torch(bilstm_model, tokenizer, bench_texts[:128], device, batch_size=16, warmup=3, runs=10)

    # 3. Tabel 6 (CM detail) + MCC + PR-AUC + McNemar
    metrics_extra = {}
    for name, pred, score in [
        ("TF-IDF + SVM", svm_pred, svm_score),
        ("IndoBERT", bert_pred, bert_prob),
        ("IndoBERT + BiLSTM", bilstm_pred, bilstm_prob),
    ]:
        cm_d = cm_hoaks_dict(y_true, pred)
        pr_auc_hoaks = average_precision_score(1 - y_true, -score if name == "TF-IDF + SVM" else 1 - score)
        metrics_extra[name] = {
            **cm_d,
            "accuracy": round(float(accuracy_score(y_true, pred)), 4),
            "f1_macro": round(float(f1_score(y_true, pred, average="macro")), 4),
            "f1_hoaks": round(float(f1_score(y_true, pred, pos_label=0)), 4),
            "mcc": round(float(matthews_corrcoef(y_true, pred)), 4),
            "pr_auc_hoaks": round(float(pr_auc_hoaks), 4),
            "roc_auc": round(float(roc_auc_score(y_true, score)), 4),
        }

    mcnemar_svm = mcnemar_test(y_true, bilstm_pred, svm_pred)
    mcnemar_bert = mcnemar_test(y_true, bilstm_pred, bert_pred)

    # 4. Tabel 8 & Tabel 9: Ekspor salah_prediksi.csv & kategori kesalahan
    err_mask = bilstm_pred != y_true
    err_df = test_df.loc[err_mask, ["source", "text", "label"]].copy()
    err_df["prediksi"] = bilstm_pred[err_mask]
    err_df["prob_valid"] = np.round(bilstm_prob[err_mask], 4)
    err_df["prob_hoaks"] = np.round(1.0 - bilstm_prob[err_mask], 4)
    err_df["panjang_kata"] = err_df["text"].astype(str).str.split().str.len()
    err_df["jenis_error"] = np.where(err_df["label"] == 0, "FN (Hoaks lolos)", "FP (Valid dikira hoaks)")
    err_df["kategori"] = [
        categorize_error(t, s, l, p)
        for t, s, l, p in zip(err_df["text"], err_df["source"], err_df["label"], err_df["prob_valid"])
    ]
    err_df.to_csv(f"{OUT_DIR}/salah_prediksi.csv", index=False)

    kat_counts = err_df["kategori"].value_counts()
    kat_df = pd.DataFrame({
        "kategori": kat_counts.index,
        "jumlah": kat_counts.values,
        "persentase": np.round(kat_counts.values / len(err_df) * 100, 1),
    })
    kat_df.to_csv(f"{OUT_DIR}/kategori_kesalahan.csv", index=False)

    # 5. Gambar 3 & Tabel 10: Interpretasi token IndoBERT-BiLSTM (Grad x Embed)
    # Agregasi token penting pada 60 sampel hoaks & 60 sampel valid yang diprediksi benar
    hoaks_ok = test_df[(y_true == 0) & (bilstm_pred == 0)].sample(min(60, int(((y_true == 0) & (bilstm_pred == 0)).sum())), random_state=SEED)
    valid_ok = test_df[(y_true == 1) & (bilstm_pred == 1)].sample(min(60, int(((y_true == 1) & (bilstm_pred == 1)).sum())), random_state=SEED)

    STOP = {"yang", "dan", "di", "ke", "dari", "ini", "itu", "dengan", "untuk", "pada", "adalah", "dalam", "tidak", "akan", "juga", "atau", "sebagai", "oleh", "tersebut", "bisa", "ada", "sudah", "saat", "karena", "namun", "agar", "hingga", "lebih", "para", "telah"}
    agg_hoaks, agg_valid = defaultdict(float), defaultdict(float)
    for txt in hoaks_ok.text.astype(str):
        ws, scs = token_attributions(bilstm_model, tokenizer, txt, target_class=0, device=device)
        for w, s in zip(ws, scs):
            if len(w) >= 3 and w.isalpha() and w not in STOP:
                agg_hoaks[w] += s
    for txt in valid_ok.text.astype(str):
        ws, scs = token_attributions(bilstm_model, tokenizer, txt, target_class=1, device=device)
        for w, s in zip(ws, scs):
            if len(w) >= 3 and w.isalpha() and w not in STOP:
                agg_valid[w] += s

    bilstm_top_hoaks = [w for w, _ in sorted(agg_hoaks.items(), key=lambda x: -x[1])[:10]]
    bilstm_top_valid = [w for w, _ in sorted(agg_valid.items(), key=lambda x: -x[1])[:10]]

    pd.DataFrame({
        "model": ["TF-IDF + SVM (koefisien)", "IndoBERT-BiLSTM (Grad x Embedding)"],
        "kelas_hoaks_top10": [", ".join(svm_top_hoaks), ", ".join(bilstm_top_hoaks)],
        "kelas_valid_top10": [", ".join(svm_top_valid), ", ".join(bilstm_top_valid)],
    }).to_csv(f"{OUT_DIR}/interpretasi_token.csv", index=False)

    # Buat Gambar 3: Visualisasi token paling berpengaruh untuk 3 contoh (1 hoaks benar, 1 valid benar, 1 salah prediksi)
    ex_hoaks = hoaks_ok.iloc[0]
    ex_valid = valid_ok.iloc[0]
    ex_err = err_df[err_df["label"] == 0].iloc[0] if (err_df["label"] == 0).any() else err_df.iloc[0]

    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5))
    examples = [
        (ex_hoaks["text"], 0, f"Benar (Hoaks | {ex_hoaks['source']})", "#d62728"),
        (ex_valid["text"], 1, f"Benar (Valid | {ex_valid['source']})", "#1f77b4"),
        (ex_err["text"], int(ex_err["prediksi"]), f"Salah Prediksi (Asli={'Hoaks' if ex_err['label']==0 else 'Valid'}, Pred={'Hoaks' if ex_err['prediksi']==0 else 'Valid'} | {ex_err['source']})", "#ff7f0e"),
    ]
    for ax, (txt, cls, title, color) in zip(axes, examples):
        ws, scs = token_attributions(bilstm_model, tokenizer, str(txt), target_class=cls, device=device)
        pairs = [(w, s) for w, s in zip(ws, scs) if len(w) >= 2 and re.match(r"^[a-z0-9]+$", w)]
        top12 = sorted(pairs, key=lambda x: -x[1])[:12][::-1]
        ax.barh([p[0] for p in top12], [p[1] for p in top12], color=color, alpha=0.85)
        ax.set_xlim(0, 1.05)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("Skor atribusi relatif (Grad x Embedding)")
        ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/visualisasi_token.png", dpi=150)
    plt.close()

    # CPU benchmark IndoBERT-BiLSTM terakhir (setelah selesai GPU attribution)
    bilstm_model_cpu = bilstm_model.to("cpu")
    bilstm_cpu_ms, _ = benchmark_torch(bilstm_model_cpu, tokenizer, bench_texts[:32], torch.device("cpu"), batch_size=8, warmup=1, runs=3)
    del bilstm_model, bilstm_model_cpu
    gc.collect()
    if use_amp:
        torch.cuda.empty_cache()

    # 6. Tabel 11: Efisiensi Model
    eff_df = pd.DataFrame([
        {
            "model": "TF-IDF + SVM",
            "jumlah_parameter": svm_params,
            "ukuran_mb": round(svm_size_mb, 2),
            "waktu_latih": f"{svm_train_sec:.1f} dtk",
            "latensi_gpu_ms": "-",
            "latensi_cpu_ms": round(svm_cpu_ms, 3),
            "throughput_gpu": "-",
        },
        {
            "model": "IndoBERT",
            "jumlah_parameter": bert_params,
            "ukuran_mb": round(bert_size_mb, 1),
            "waktu_latih": "~27,0 mnt (5 epoch)",
            "latensi_gpu_ms": round(bert_gpu_ms, 2),
            "latensi_cpu_ms": round(bert_cpu_ms, 2),
            "throughput_gpu": round(bert_gpu_tps, 1),
        },
        {
            "model": "IndoBERT + BiLSTM",
            "jumlah_parameter": bilstm_params,
            "ukuran_mb": round(bilstm_size_mb, 1),
            "waktu_latih": "~23,5 mnt (4 epoch, ES)",
            "latensi_gpu_ms": round(bilstm_gpu_ms, 2),
            "latensi_cpu_ms": round(bilstm_cpu_ms, 2),
            "throughput_gpu": round(bilstm_gpu_tps, 1),
        },
    ])
    eff_df.to_csv(f"{OUT_DIR}/efisiensi_model.csv", index=False)

    summary = {
        "metrics_extra": metrics_extra,
        "mcnemar_bilstm_vs_svm": mcnemar_svm,
        "mcnemar_bilstm_vs_indobert": mcnemar_bert,
        "total_salah_bilstm": int(len(err_df)),
        "total_uji": int(len(test_df)),
        "svm_top_hoaks": svm_top_hoaks,
        "svm_top_valid": svm_top_valid,
        "bilstm_top_hoaks": bilstm_top_hoaks,
        "bilstm_top_valid": bilstm_top_valid,
    }
    json.dump(summary, open(f"{OUT_DIR}/ringkasan_evaluasi_p6.json", "w"), indent=2)
    print("\n=== RINGKASAN EVALUASI PROGRESS 6 ===")
    print(json.dumps(summary, indent=2))
    print("\n=== EFISIENSI MODEL ===")
    print(eff_df.to_string(index=False))
    print("\n=== KATEGORI KESALAHAN ===")
    print(kat_df.to_string(index=False))


if __name__ == "__main__":
    main()
