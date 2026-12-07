"""
Melanjutkan Full Grid Search E3 (64 kombinasi) untuk IndoBERT + BiLSTM tanpa mengulang
baseline klasik, IndoBERT dasar, maupun kandidat yang sudah ada di grid_search_results.csv.

Dirancang hemat RAM & VRAM (micro_batch=8 + gradient accumulation, tanpa TF-IDF)
agar aman berjalan paralel di server H200 MIG 16 GB.

Jalankan:
    python -u training/lanjut_full_grid.py 2>&1 | tee log_full_grid.txt
"""
import gc
import itertools
import json
import math
import os
import random
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "..", "Dataset Certan Fake News", "merged")
OUT_DIR = os.path.join(BASE, "hasil_training")
os.makedirs(OUT_DIR, exist_ok=True)

MODEL_NAME = "indobenchmark/indobert-base-p1"
SEED = 42
WARMUP = 0.1
LR_HEAD = 1e-3
EPOCHS = 5
PATIENCE = 2
TUNE_MAX_SAMPLES = 12_000
TUNE_EPOCHS = 2
MAX_MICRO_BATCH = int(os.environ.get("MAX_MICRO_BATCH", "8"))
VAL_BATCH = int(os.environ.get("VAL_BATCH", "16"))

TUNE_SPACE = {
    "lr_bert": [1e-5, 2e-5, 3e-5, 5e-5],
    "batch_size": [16, 32],
    "max_len": [128, 256],
    "lstm_hidden": [128, 256],
    "dropout": [0.1, 0.3],
}


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def stratified_subset(df, n_max, seed=SEED):
    if n_max is None or n_max >= len(df):
        return df
    frac = n_max / len(df)
    sub = df.groupby(["label", "source"], group_keys=False).sample(frac=frac, random_state=seed)
    return sub.sample(frac=1, random_state=seed).reset_index(drop=True)


class TextDataset(Dataset):
    def __init__(self, df):
        self.texts = df.text.astype(str).tolist()
        self.labels = df.label.astype(int).tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i], self.labels[i]


class IndoBERTBiLSTM(nn.Module):
    def __init__(self, model_name, lstm_hidden=256, dropout=0.3):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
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


def make_loaders(tokenizer, tr_df, va_df, te_df=None, batch_size=32, max_len=256):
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
    te_loader = DataLoader(TextDataset(te_df), batch_size=VAL_BATCH, collate_fn=_collate) if te_df is not None else None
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


def train_one(tr_loader, va_loader, accum, epochs, lr_bert, lstm_hidden, dropout, device, use_amp, ckpt=None, early_stop=False):
    set_seed(SEED)
    model = IndoBERTBiLSTM(MODEL_NAME, lstm_hidden=lstm_hidden, dropout=dropout).to(device)
    bert_ids = {id(p) for p in model.bert.parameters()}
    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.bert.parameters()), "lr": lr_bert},
            {"params": [p for p in model.parameters() if id(p) not in bert_ids], "lr": LR_HEAD},
        ],
        weight_decay=0.01,
    )
    total_steps = math.ceil(len(tr_loader) / accum) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss()

    history, best_score, best_rec, bad_epochs = [], -1.0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        running, t0 = 0.0, time.time()
        optimizer.zero_grad()
        for step, b in enumerate(tr_loader, 1):
            y = b.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in b.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(**batch)
            loss = loss_fn(logits.float(), y) / accum
            scaler.scale(loss).backward()
            if step % accum == 0 or step == len(tr_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()
            running += loss.item() * accum
            if step % 300 == 0 or step == len(tr_loader):
                el = time.time() - t0
                print(
                    f"epoch {epoch} | {step}/{len(tr_loader)} | loss {running / step:.4f} | "
                    f"{el / 60:.1f} mnt, sisa ~{el / step * (len(tr_loader) - step) / 60:.1f} mnt"
                )

        y_val, p_val = predict_proba(model, va_loader, device, use_amp)
        pred_val = (p_val >= 0.5).astype(int)
        rec = {
            "epoch": epoch,
            "train_loss": running / len(tr_loader),
            "val_acc": accuracy_score(y_val, pred_val),
            "val_f1": f1_score(y_val, pred_val, average="macro"),
            "val_f1_hoaks": f1_score(y_val, pred_val, pos_label=0),
        }
        history.append(rec)
        print(
            f"Epoch {epoch}: loss={rec['train_loss']:.4f} val_acc={rec['val_acc']:.4f} "
            f"val_f1_macro={rec['val_f1']:.4f} val_f1_hoaks={rec['val_f1_hoaks']:.4f}"
        )

        if rec["val_f1"] > best_score:
            best_score, best_rec, bad_epochs = rec["val_f1"], rec, 0
            if ckpt:
                torch.save(model.state_dict(), ckpt)
        else:
            bad_epochs += 1
            if early_stop and bad_epochs >= PATIENCE:
                print("Early stopping")
                break

    if ckpt:
        model.load_state_dict(torch.load(ckpt, map_location=device))
        return model, best_rec, history

    del model, optimizer, scheduler, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return None, best_rec, history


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
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    tune_tr_df = stratified_subset(train_df, TUNE_MAX_SAMPLES)
    tune_va_df = stratified_subset(val_df, max(2000, TUNE_MAX_SAMPLES // 4))

    keys = ["lr_bert", "batch_size", "max_len", "lstm_hidden", "dropout"]
    candidates = [dict(zip(keys, vals)) for vals in itertools.product(*(TUNE_SPACE[k] for k in keys))]

    grid_path = f"{OUT_DIR}/grid_search_results.csv"
    done_rows = pd.read_csv(grid_path).drop(columns="peringkat", errors="ignore").to_dict("records") if os.path.exists(grid_path) else []
    done_keys = {tuple(float(r[k]) if k in ("lr_bert", "dropout") else int(r[k]) for k in keys) for r in done_rows}

    print(f"Antrean Full Grid E3: {len(candidates)} total | sudah selesai: {len(done_keys)} | sisa: {len(candidates) - len(done_keys)}")
    for idx, cfg in enumerate(candidates, 1):
        sig = tuple(float(cfg[k]) if k in ("lr_bert", "dropout") else int(cfg[k]) for k in keys)
        if sig in done_keys:
            print(f"[{idx}/{len(candidates)}] [LEWATI] {cfg}")
            continue

        print(f"\n[{idx}/{len(candidates)}] >>> MULAI: {cfg}")
        tr_l, va_l, _, ac = make_loaders(
            tokenizer, tune_tr_df, tune_va_df, batch_size=cfg["batch_size"], max_len=cfg["max_len"]
        )
        _, best_rec, _ = train_one(
            tr_l, va_l, ac, TUNE_EPOCHS, cfg["lr_bert"], cfg["lstm_hidden"], cfg["dropout"], device, use_amp
        )
        done_rows.append(
            {
                **cfg,
                "val_f1_macro": round(best_rec["val_f1"], 4),
                "val_acc": round(best_rec["val_acc"], 4),
                "val_f1_hoaks": round(best_rec["val_f1_hoaks"], 4),
            }
        )
        done_keys.add(sig)
        grid_df = (
            pd.DataFrame(done_rows)
            .drop(columns="peringkat", errors="ignore")
            .sort_values("val_f1_macro", ascending=False)
            .reset_index(drop=True)
        )
        grid_df.insert(0, "peringkat", range(1, len(grid_df) + 1))
        grid_df.to_csv(grid_path, index=False)

    grid_df = pd.read_csv(grid_path).sort_values("val_f1_macro", ascending=False).reset_index(drop=True)
    print("\n=== TOP 5 FULL GRID E3 (64 KOMBINASI) ===")
    print(grid_df.head(5).to_string(index=False))

    top = grid_df.iloc[0]
    best_cfg = {
        "lr_bert": float(top["lr_bert"]),
        "batch_size": int(top["batch_size"]),
        "max_len": int(top["max_len"]),
        "lstm_hidden": int(top["lstm_hidden"]),
        "dropout": float(top["dropout"]),
    }
    cfg_path = f"{OUT_DIR}/indobert_bilstm_config.json"
    saved_cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    same_winner = (
        abs(saved_cfg.get("lr_bert", -1) - best_cfg["lr_bert"]) < 1e-12
        and saved_cfg.get("batch_size", 32) == best_cfg["batch_size"]
        and saved_cfg.get("max_len", 256) == best_cfg["max_len"]
        and saved_cfg.get("lstm_hidden") == best_cfg["lstm_hidden"]
        and abs(saved_cfg.get("dropout", -1) - best_cfg["dropout"]) < 1e-9
    )
    if same_winner and os.path.exists(f"{OUT_DIR}/indobert_bilstm.pt"):
        print("\nPemenang #1 masih sama dengan model penuh yang sudah tersimpan; tidak perlu latih ulang IndoBERT + BiLSTM.")
        return

    print("\nKonfigurasi baru lebih baik! Melatih penuh IndoBERT + BiLSTM:", best_cfg)
    test_df = pd.read_csv(f"{DATA_DIR}/test.csv")
    tr_l, va_l, te_l, ac = make_loaders(
        tokenizer, train_df, val_df, test_df, batch_size=best_cfg["batch_size"], max_len=best_cfg["max_len"]
    )
    ckpt = f"{OUT_DIR}/indobert_bilstm.pt"
    model, _, history = train_one(
        tr_l, va_l, ac, EPOCHS, best_cfg["lr_bert"], best_cfg["lstm_hidden"], best_cfg["dropout"],
        device, use_amp, ckpt=ckpt, early_stop=True,
    )
    json.dump(history, open(f"{OUT_DIR}/indobert_bilstm_history.json", "w"), indent=2)
    json.dump(
        {"lr_bert": best_cfg["lr_bert"], "lr_head": LR_HEAD, "accum": ac,
         "lstm_hidden": best_cfg["lstm_hidden"], "dropout": best_cfg["dropout"],
         "batch_size": best_cfg["batch_size"], "max_len": best_cfg["max_len"]},
        open(cfg_path, "w"),
        indent=2,
    )

    y_true, p_score = predict_proba(model, te_l, device, use_amp)
    y_pred = (p_score >= 0.5).astype(int)
    print(classification_report(y_true, y_pred, target_names=["hoaks", "valid"], digits=4))

    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    ph, rh, f1h, _ = precision_recall_fscore_support(y_true, y_pred, pos_label=0, average="binary", zero_division=0)
    row = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": p,
        "recall": r,
        "f1": f1,
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "precision_hoaks": ph,
        "recall_hoaks": rh,
        "f1_hoaks": f1h,
        "roc_auc": roc_auc_score(y_true, p_score),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "pr_auc_hoaks": average_precision_score(1 - y_true, 1 - p_score),
    }
    cmp_path = f"{OUT_DIR}/perbandingan_model.csv"
    if os.path.exists(cmp_path):
        res_df = pd.read_csv(cmp_path, index_col=0)
        for k, v in row.items():
            res_df.loc["IndoBERT + BiLSTM", k] = round(v, 4)
        res_df.to_csv(cmp_path)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["hoaks", "valid"])
    ax.set_yticks([0, 1], ["hoaks", "valid"])
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title("IndoBERT + BiLSTM", fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/cm_5_IndoBERT_BiLSTM.png", dpi=150)
    plt.close()

    ps_path = f"{OUT_DIR}/akurasi_per_sumber.csv"
    if os.path.exists(ps_path):
        ps_df = pd.read_csv(ps_path, index_col=0)
        tmp = test_df[["source", "label"]].copy()
        tmp["benar"] = y_pred == tmp.label.values
        ps_df["IndoBERT + BiLSTM"] = tmp.groupby("source")["benar"].mean().round(4)
        ps_df.to_csv(ps_path)

    print("Hasil akhir IndoBERT + BiLSTM diperbarui:", {k: round(v, 4) for k, v in row.items()})


if __name__ == "__main__":
    main()
