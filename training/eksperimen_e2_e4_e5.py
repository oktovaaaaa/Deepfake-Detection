"""
Antrean Eksperimen Lanjutan untuk Melengkapi Progress 5 & 6:
- E2: Uji lintas sumber (source-held-out) pada 4 sumber dua kelas -> hasil_e2_lintas_sumber.csv
- E4: Ablasi arsitektur A2 (encoder dibekukan) & A3 (hidden BiLSTM 128) -> hasil_ablasi_e4_e5.csv
- E5: Ablasi pembersihan teks A4 (teks mentah di merged_raw/) -> hasil_ablasi_e4_e5.csv

Dirancang hemat RAM & VRAM (micro_batch=8, val_batch=16, tanpa TF-IDF) dan otomatis resume
jika terputus (melewati skenario yang sudah tercatat di CSV).

Jalankan di server:
    tmux new -s hoaks_e2_e4_e5
    tmux set mouse on && cd ~/projects/deteksi-hoaks && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 .venv/bin/python -u training/eksperimen_e2_e4_e5.py 2>&1 | tee log_e2_e4_e5.txt
"""
import gc
import json
import math
import os
import random
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "..", "Dataset Certan Fake News", "merged")
RAW_DIR = os.path.join(BASE, "..", "Dataset Certan Fake News", "merged_raw")
OUT_DIR = os.path.join(BASE, "hasil_training")
os.makedirs(OUT_DIR, exist_ok=True)

MODEL_NAME = "indobenchmark/indobert-base-p1"
SEED = 42
EPOCHS = 5
PATIENCE = 2
WARMUP = 0.1
LR_BERT = 2e-5
LR_HEAD = 1e-3
BATCH_SIZE = 32
MAX_LEN = 256
DROPOUT = 0.1
MAX_MICRO_BATCH = int(os.environ.get("MAX_MICRO_BATCH", "8"))
VAL_BATCH = int(os.environ.get("VAL_BATCH", "16"))

E2_SOURCES = [
    "political_hoax_local",
    "satria_data_2020",
    "idnhoaxcorpus_twitter",
    "hoaxnews_irfanqs",
]


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


class TextDataset(Dataset):
    def __init__(self, df):
        self.texts = df.text.astype(str).tolist()
        self.labels = df.label.astype(int).tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i], self.labels[i]


class IndoBERTBiLSTM(nn.Module):
    def __init__(self, model_name, lstm_hidden=256, dropout=0.1, freeze_bert=False):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        if freeze_bert:
            for p in self.bert.parameters():
                p.requires_grad = False
        self.lstm = nn.LSTM(self.bert.config.hidden_size, lstm_hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(lstm_hidden * 4, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        seq = self.bert(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
        ).last_hidden_state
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


def make_loaders(tokenizer, tr_df, va_df, te_df, batch_size=BATCH_SIZE, max_len=MAX_LEN):
    micro = min(batch_size, MAX_MICRO_BATCH)
    accum = max(1, math.ceil(batch_size / micro))

    def _collate(batch):
        texts, labels = zip(*batch)
        enc = tokenizer(list(texts), truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(labels)
        return enc

    tr_loader = DataLoader(
        TextDataset(tr_df),
        batch_size=micro,
        shuffle=True,
        collate_fn=_collate,
        generator=torch.Generator().manual_seed(SEED),
    )
    va_loader = DataLoader(TextDataset(va_df), batch_size=VAL_BATCH, collate_fn=_collate)
    te_loader = DataLoader(TextDataset(te_df), batch_size=VAL_BATCH, collate_fn=_collate)
    return tr_loader, va_loader, te_loader, accum


@torch.no_grad()
def predict_proba(model, loader, device, use_amp):
    model.eval()
    probs, labels = [], []
    for b in loader:
        labels.append(b.pop("labels"))
        batch = {k: v.to(device) for k, v in b.items()}
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(**batch)
        probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu())
    return torch.cat(labels).numpy(), torch.cat(probs).numpy()


def eval_metrics(y_true, p_score):
    y_pred = (p_score >= 0.5).astype(int)
    ph, rh, f1h, _ = precision_recall_fscore_support(y_true, y_pred, pos_label=0, average="binary", zero_division=0)
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_hoaks": round(float(ph), 4),
        "recall_hoaks": round(float(rh), 4),
        "f1_hoaks": round(float(f1h), 4),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "pr_auc_hoaks": round(float(average_precision_score(1 - y_true, 1 - p_score)), 4),
    }


def train_and_eval(tokenizer, tr_df, va_df, te_df, device, use_amp, lstm_hidden=256, dropout=DROPOUT, freeze_bert=False, tag=""):
    set_seed(SEED)
    tr_l, va_l, te_l, accum = make_loaders(tokenizer, tr_df, va_df, te_df)
    model = IndoBERTBiLSTM(MODEL_NAME, lstm_hidden=lstm_hidden, dropout=dropout, freeze_bert=freeze_bert).to(device)

    if freeze_bert:
        params = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": LR_HEAD}]
    else:
        bert_ids = {id(p) for p in model.bert.parameters()}
        params = [
            {"params": list(model.bert.parameters()), "lr": LR_BERT},
            {"params": [p for p in model.parameters() if id(p) not in bert_ids], "lr": LR_HEAD},
        ]

    optimizer = torch.optim.AdamW(params, weight_decay=0.01)
    total_steps = math.ceil(len(tr_l) / accum) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss()

    best_score, best_state, bad_epochs, stop_epoch = -1.0, None, 0, 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        if freeze_bert:
            model.bert.eval()
        running, t0 = 0.0, time.time()
        optimizer.zero_grad()
        for step, b in enumerate(tr_l, 1):
            y = b.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in b.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**batch)
            loss = loss_fn(logits.float(), y) / accum
            scaler.scale(loss).backward()
            if step % accum == 0 or step == len(tr_l):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
            running += loss.item() * accum
            if step % 600 == 0 or step == len(tr_l):
                el = time.time() - t0
                print(
                    f"[{tag}] epoch {epoch} | {step}/{len(tr_l)} | loss {running / step:.4f} | "
                    f"{el / 60:.1f} mnt, sisa ~{el / step * (len(tr_l) - step) / 60:.1f} mnt"
                )

        y_val, p_val = predict_proba(model, va_l, device, use_amp)
        val_f1 = f1_score(y_val, (p_val >= 0.5).astype(int), average="macro")
        print(f"[{tag}] Epoch {epoch}: loss={running / len(tr_l):.4f} val_f1_macro={val_f1:.4f}")
        stop_epoch = epoch

        if val_f1 > best_score:
            best_score, bad_epochs = val_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"[{tag}] Early stopping di epoch {epoch}")
                break

    model.load_state_dict(best_state)
    y_true, p_score = predict_proba(model, te_l, device, use_amp)
    metrics = eval_metrics(y_true, p_score)
    metrics["epoch_berhenti"] = stop_epoch

    del model, optimizer, scheduler, scaler, best_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def get_split_acak_per_source(tokenizer, test_df, device, use_amp):
    """Hitung Macro-F1 split acak untuk 4 sumber E2 memakai indobert_bilstm.pt yang sudah ada."""
    ckpt = f"{OUT_DIR}/indobert_bilstm.pt"
    if not os.path.exists(ckpt):
        return {}
    cfg = json.load(open(f"{OUT_DIR}/indobert_bilstm_config.json"))
    model = IndoBERTBiLSTM(
        MODEL_NAME, lstm_hidden=cfg.get("lstm_hidden", 256), dropout=cfg.get("dropout", 0.1)
    ).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    _, _, te_l, _ = make_loaders(tokenizer, test_df.iloc[:16], test_df.iloc[:16], test_df)
    y_true, p_score = predict_proba(model, te_l, device, use_amp)
    y_pred = (p_score >= 0.5).astype(int)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out = {}
    for src in E2_SOURCES:
        m = test_df["source"].values == src
        out[src] = round(float(f1_score(y_true[m], y_pred[m], average="macro")), 4)
    return out


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if use_amp:
        free_b, total_b = torch.cuda.mem_get_info(0)
        print(f"GPU: {torch.cuda.get_device_name(0)} | kosong {free_b / 1e9:.1f} / {total_b / 1e9:.1f} GB")
    print(f"Mode hemat: MAX_MICRO_BATCH={MAX_MICRO_BATCH} VAL_BATCH={VAL_BATCH} AMP={use_amp}")

    train_df = pd.read_csv(f"{DATA_DIR}/train.csv")
    val_df = pd.read_csv(f"{DATA_DIR}/val.csv")
    test_df = pd.read_csv(f"{DATA_DIR}/test.csv")
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # ==========================================================
    # BAGIAN 1: E2 (UJI LINTAS SUMBER / SOURCE-HELD-OUT)
    # ==========================================================
    e2_path = f"{OUT_DIR}/hasil_e2_lintas_sumber.csv"
    e2_rows = pd.read_csv(e2_path).to_dict("records") if os.path.exists(e2_path) else []
    done_e2 = {r["sumber_uji"] for r in e2_rows}
    split_acak_f1 = get_split_acak_per_source(tokenizer, test_df, device, use_amp)
    print("Macro-F1 split acak (referensi E2):", split_acak_f1)

    for idx, src in enumerate(E2_SOURCES, 1):
        if src in done_e2:
            print(f"[E2 {idx}/4] [LEWATI] {src} sudah selesai.")
            continue
        print(f"\n========== [E2 {idx}/4] Uji Lintas Sumber: {src} ==========")
        te_e2 = full_df[full_df.source == src].reset_index(drop=True)
        rem = full_df[full_df.source != src].sample(frac=1, random_state=SEED).reset_index(drop=True)
        rem["_r"] = rem.groupby(["label", "source"]).cumcount() / rem.groupby(["label", "source"])["label"].transform("size")
        tr_e2 = rem[rem._r < 0.9].drop(columns="_r").reset_index(drop=True)
        va_e2 = rem[rem._r >= 0.9].drop(columns="_r").reset_index(drop=True)
        print(f"Train={len(tr_e2)}, Val={len(va_e2)}, Test({src})={len(te_e2)}")

        m = train_and_eval(tokenizer, tr_e2, va_e2, te_e2, device, use_amp, lstm_hidden=256, dropout=DROPOUT, tag=f"E2:{src}")
        f1_acak = split_acak_f1.get(src, np.nan)
        e2_rows.append({
            "sumber_uji": src,
            "jumlah_uji": len(te_e2),
            "macro_f1_lintas_sumber": m["macro_f1"],
            "macro_f1_split_acak": f1_acak,
            "penurunan": round(f1_acak - m["macro_f1"], 4) if not np.isnan(f1_acak) else np.nan,
            "recall_hoaks": m["recall_hoaks"],
            "f1_hoaks": m["f1_hoaks"],
            "accuracy": m["accuracy"],
            "mcc": m["mcc"],
            "pr_auc_hoaks": m["pr_auc_hoaks"],
            "epoch_berhenti": m["epoch_berhenti"],
        })
        pd.DataFrame(e2_rows).to_csv(e2_path, index=False)
        print(f"[E2 {idx}/4] Selesai {src}: {e2_rows[-1]}")

    # ==========================================================
    # BAGIAN 2: E4 & E5 (ABLASI ARSITEKTUR & PEMBERSIHAN TEKS)
    # ==========================================================
    ab_path = f"{OUT_DIR}/hasil_ablasi_e4_e5.csv"
    ab_rows = pd.read_csv(ab_path).to_dict("records") if os.path.exists(ab_path) else []
    done_ab = {r["varian"] for r in ab_rows}

    # Ambil baseline Konfigurasi penuh & A1 dari perbandingan_model.csv jika belum tercatat
    cmp_df = pd.read_csv(f"{OUT_DIR}/perbandingan_model.csv", index_col=0)
    base_f1 = float(cmp_df.loc["IndoBERT + BiLSTM", "f1_macro"])
    if "Konfigurasi penuh" not in done_ab:
        ab_rows.append({
            "varian": "Konfigurasi penuh",
            "perubahan": "Tidak ada (IndoBERT + BiLSTM, hidden=256, drop=0.1)",
            "macro_f1": round(base_f1, 4),
            "f1_hoaks": round(float(cmp_df.loc["IndoBERT + BiLSTM", "f1_hoaks"]), 4),
            "selisih_macro_f1": 0.0,
            "accuracy": round(float(cmp_df.loc["IndoBERT + BiLSTM", "accuracy"]), 4),
            "recall_hoaks": round(float(cmp_df.loc["IndoBERT + BiLSTM", "recall_hoaks"]), 4),
            "epoch_berhenti": 4,
        })
        done_ab.add("Konfigurasi penuh")
    if "A1: tanpa BiLSTM" not in done_ab:
        a1_f1 = float(cmp_df.loc["IndoBERT", "f1_macro"])
        ab_rows.append({
            "varian": "A1: tanpa BiLSTM",
            "perubahan": "IndoBERT saja",
            "macro_f1": round(a1_f1, 4),
            "f1_hoaks": round(float(cmp_df.loc["IndoBERT", "f1_hoaks"]), 4),
            "selisih_macro_f1": round(a1_f1 - base_f1, 4),
            "accuracy": round(float(cmp_df.loc["IndoBERT", "accuracy"]), 4),
            "recall_hoaks": round(float(cmp_df.loc["IndoBERT", "recall_hoaks"]), 4),
            "epoch_berhenti": 5,
        })
        done_ab.add("A1: tanpa BiLSTM")
    pd.DataFrame(ab_rows).to_csv(ab_path, index=False)

    ablations = [
        ("A2: encoder dibekukan", "Hanya BiLSTM + classifier dilatih", train_df, val_df, test_df, 256, DROPOUT, True),
        ("A3: hidden BiLSTM diubah", "Hidden BiLSTM 128 (vs 256)", train_df, val_df, test_df, 128, DROPOUT, False),
    ]
    if os.path.exists(f"{RAW_DIR}/train.csv"):
        ablations.append((
            "A4: tanpa pembersihan penanda sumber",
            "Teks mentah (merged_raw/)",
            pd.read_csv(f"{RAW_DIR}/train.csv"),
            pd.read_csv(f"{RAW_DIR}/val.csv"),
            pd.read_csv(f"{RAW_DIR}/test.csv"),
            256,
            DROPOUT,
            False,
        ))
    else:
        print("[PERINGATAN] Folder merged_raw/ belum ada di server; A4 (E5) dilewati.")

    for varian, desc, tr_a, va_a, te_a, hid, drp, frz in ablations:
        if varian in done_ab:
            print(f"[Ablasi] [LEWATI] {varian} sudah selesai.")
            continue
        print(f"\n========== [Ablasi] {varian} ==========")
        m = train_and_eval(tokenizer, tr_a, va_a, te_a, device, use_amp, lstm_hidden=hid, dropout=drp, freeze_bert=frz, tag=varian)
        ab_rows.append({
            "varian": varian,
            "perubahan": desc,
            "macro_f1": m["macro_f1"],
            "f1_hoaks": m["f1_hoaks"],
            "selisih_macro_f1": round(m["macro_f1"] - base_f1, 4),
            "accuracy": m["accuracy"],
            "recall_hoaks": m["recall_hoaks"],
            "epoch_berhenti": m["epoch_berhenti"],
        })
        pd.DataFrame(ab_rows).to_csv(ab_path, index=False)
        print(f"[Ablasi] Selesai {varian}: {ab_rows[-1]}")

    print("\n=== SELESAI E2, E4, E5 ===")
    print("\n--- E2 (hasil_e2_lintas_sumber.csv) ---")
    print(pd.read_csv(e2_path).to_string(index=False))
    print("\n--- E4 & E5 (hasil_ablasi_e4_e5.csv) ---")
    print(pd.read_csv(ab_path).to_string(index=False))


if __name__ == "__main__":
    main()
