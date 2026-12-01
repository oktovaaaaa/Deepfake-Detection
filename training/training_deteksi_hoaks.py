# %% [markdown]
# # Deteksi Berita Hoaks Bahasa Indonesia
# Baseline panjang teks, TF-IDF + LogReg/SVM, IndoBERT, IndoBERT + BiLSTM. Label: 1 = valid, 0 = hoaks.

# %% [markdown]
# ## 1. Konfigurasi

# %%
import os, sys, gc, json, math, random, time, re, itertools

IN_COLAB = "google.colab" in sys.modules
IN_NOTEBOOK = "ipykernel" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    DATA_DIR = "/content/drive/MyDrive/certan/merged"
    OUT_DIR = "/content/drive/MyDrive/certan/hasil_training"
else:
    BASE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
    DATA_DIR = os.path.join(BASE, "..", "Dataset Certan Fake News", "merged")
    OUT_DIR = os.path.join(BASE, "hasil_training")
os.makedirs(OUT_DIR, exist_ok=True)

MODEL_NAME = "indobenchmark/indobert-base-p1"
MAX_LEN = 256
EPOCHS = 5
LR_BERT = 2e-5
LR_HEAD = 1e-3
WARMUP = 0.1
PATIENCE = 2
SEED = 42
SKIP_IF_TRAINED = True

# Tuning hyperparameter E3 (Tabel 3 Laporan Progress 5)
RUN_TUNING_E3 = True
TUNE_FULL_GRID = False     # False = 10 kandidat terfokus (cepat di Colab); True = 64 kombinasi penuh
TUNE_MAX_SAMPLES = 12_000  # None = pakai seluruh 60.914 data latih saat tuning
TUNE_EPOCHS = 2
TUNE_SPACE = {
    "lr_bert": [1e-5, 2e-5, 3e-5, 5e-5],
    "batch_size": [16, 32],
    "max_len": [128, 256],
    "lstm_hidden": [128, 256],
    "dropout": [0.1, 0.3],
}

# %%
import numpy as np
import pandas as pd
import matplotlib
if not IN_NOTEBOOK:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, f1_score,
                             confusion_matrix, classification_report, roc_auc_score)
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()


def show(obj):
    if IN_NOTEBOOK:
        from IPython.display import display
        display(obj)
    else:
        print(obj.to_string() if isinstance(obj, pd.DataFrame) else obj)


def show_plot(path):
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.show() if IN_NOTEBOOK else plt.close()


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


set_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    free_b, total_b = torch.cuda.mem_get_info(0)
    gpu_mem = free_b / 1e9
    print(f"GPU: {torch.cuda.get_device_name(0)} | kosong {gpu_mem:.1f} / {total_b / 1e9:.1f} GB")
else:
    gpu_mem = 0
    print("PERINGATAN: GPU tidak terdeteksi, training IndoBERT akan sangat lambat.")

if gpu_mem >= 14:  MAX_MICRO_BATCH = 32
elif gpu_mem >= 7: MAX_MICRO_BATCH = 16
else:              MAX_MICRO_BATCH = 8
BATCH_SIZE = 32
USE_AMP = device.type == "cuda"
print(f"MAX_MICRO_BATCH={MAX_MICRO_BATCH} BATCH_SIZE={BATCH_SIZE} MAX_LEN={MAX_LEN} AMP={USE_AMP}")

# %% [markdown]
# ## 2. Data

# %%
train_df = pd.read_csv(f"{DATA_DIR}/train.csv")
val_df = pd.read_csv(f"{DATA_DIR}/val.csv")
test_df = pd.read_csv(f"{DATA_DIR}/test.csv")
for d in (train_df, val_df, test_df):
    d["text"] = d["text"].astype(str)

show(pd.DataFrame({n: {"jumlah": len(d), "valid": (d.label == 1).sum(), "hoaks": (d.label == 0).sum()}
                   for n, d in [("train", train_df), ("val", val_df), ("test", test_df)]}).T)

info = train_df.assign(kata=train_df.text.str.split().str.len(), is_hoaks=train_df.label == 0).groupby("source").agg(
    jumlah=("label", "size"), persen_hoaks=("is_hoaks", "mean"), median_kata=("kata", "median"))
info["persen_hoaks"] = (info.persen_hoaks * 100).round(1)
show(info.sort_values("persen_hoaks"))

# %% [markdown]
# ## 3. Evaluasi

# %%
RESULTS, PER_SOURCE, HISTORIES = {}, {}, {}


def evaluate(name, y_true, y_pred, y_score=None):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    ph, rh, f1h, _ = precision_recall_fscore_support(y_true, y_pred, pos_label=0, average="binary", zero_division=0)
    RESULTS[name] = {"accuracy": accuracy_score(y_true, y_pred), "precision": p, "recall": r, "f1": f1,
                     "f1_macro": f1_score(y_true, y_pred, average="macro"),
                     "precision_hoaks": ph, "recall_hoaks": rh, "f1_hoaks": f1h,
                     "roc_auc": roc_auc_score(y_true, y_score) if y_score is not None else np.nan}
    print(f"===== {name} =====")
    print(classification_report(y_true, y_pred, target_names=["hoaks", "valid"], digits=4))

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["hoaks", "valid"]); ax.set_yticks([0, 1], ["hoaks", "valid"])
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual"); ax.set_title(name, fontsize=10)
    show_plot(f"{OUT_DIR}/cm_{len(RESULTS)}_{re.sub(r'[^A-Za-z0-9]+', '_', name)}.png")

    tmp = test_df[["source", "label"]].copy()
    tmp["is_hoaks"] = tmp.label == 0
    tmp["benar"] = y_pred == tmp.label.values
    ps = tmp.groupby("source").agg(n=("label", "size"), persen_hoaks=("is_hoaks", "mean"), akurasi=("benar", "mean"))
    ps["persen_hoaks"] = (ps.persen_hoaks * 100).round(1)
    PER_SOURCE[name] = ps.akurasi.round(4)
    show(ps.round(4))

# %% [markdown]
# ## 4. Baseline panjang teks

# %%
def length_feature(s):
    return np.log1p(s.str.split().str.len().values).reshape(-1, 1)


len_model = LogisticRegression().fit(length_feature(train_df.text), train_df.label)
X_len = length_feature(test_df.text)
evaluate("Baseline panjang teks", test_df.label, len_model.predict(X_len), len_model.predict_proba(X_len)[:, 1])

# %% [markdown]
# ## 5. TF-IDF + Logistic Regression / SVM

# %%
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=300_000)
X_train = tfidf.fit_transform(train_df.text)
X_val, X_test = tfidf.transform(val_df.text), tfidf.transform(test_df.text)


def tune(make_model, Cs):
    best = None
    for C in Cs:
        m = make_model(C).fit(X_train, train_df.label)
        f1 = f1_score(val_df.label, m.predict(X_val))
        print(f"C={C}: F1 val = {f1:.4f}")
        if best is None or f1 > best[0]:
            best = (f1, m)
    return best[1]


lr_model = tune(lambda C: LogisticRegression(C=C, max_iter=3000), [0.5, 2, 8])
svm_model = tune(lambda C: LinearSVC(C=C), [0.1, 0.5, 2])
evaluate("TF-IDF + LogReg", test_df.label, lr_model.predict(X_test), lr_model.predict_proba(X_test)[:, 1])
evaluate("TF-IDF + SVM", test_df.label, svm_model.predict(X_test), svm_model.decision_function(X_test))

names = np.array(tfidf.get_feature_names_out())
coef = lr_model.coef_[0]
show(pd.DataFrame({"penanda valid": names[np.argsort(coef)[-25:][::-1]],
                   "penanda hoaks": names[np.argsort(coef)[:25]]}))

# %% [markdown]
# ## 6. Dataset IndoBERT

# %%
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

sample = train_df.text.sample(min(2000, len(train_df)), random_state=SEED).tolist()
n_tok = np.array([len(x) for x in tokenizer(sample, truncation=False)["input_ids"]])
print(f"Median token {np.median(n_tok):.0f} | terpotong di MAX_LEN: {(n_tok > MAX_LEN).mean() * 100:.1f}%")


class TextDataset(Dataset):
    def __init__(self, df):
        self.texts, self.labels = df.text.tolist(), df.label.astype(int).tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i], self.labels[i]


def batch_plan(target_batch):
    micro = min(target_batch, MAX_MICRO_BATCH)
    return micro, max(1, math.ceil(target_batch / micro))


def make_collate(max_len=MAX_LEN):
    def _collate(batch):
        texts, labels = zip(*batch)
        enc = tokenizer(list(texts), truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(labels)
        return enc
    return _collate


def make_loaders(tr_df, va_df, te_df=None, batch_size=BATCH_SIZE, max_len=MAX_LEN):
    micro, accum = batch_plan(batch_size)
    col = make_collate(max_len)
    tr_loader = DataLoader(TextDataset(tr_df), batch_size=micro, shuffle=True, collate_fn=col,
                           generator=torch.Generator().manual_seed(SEED))
    va_loader = DataLoader(TextDataset(va_df), batch_size=micro * 2, collate_fn=col)
    te_loader = DataLoader(TextDataset(te_df), batch_size=micro * 2, collate_fn=col) if te_df is not None else None
    return tr_loader, va_loader, te_loader, accum


def make_infer_loader(df, max_len=MAX_LEN, batch_size=16):
    return DataLoader(TextDataset(df), batch_size=batch_size, collate_fn=make_collate(max_len))


train_loader, val_loader, test_loader, ACCUM = make_loaders(train_df, val_df, test_df, BATCH_SIZE, MAX_LEN)

# %% [markdown]
# ## 7. Model

# %%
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

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        seq = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                        token_type_ids=token_type_ids).last_hidden_state
        packed = nn.utils.rnn.pack_padded_sequence(seq, attention_mask.sum(1).cpu(), batch_first=True,
                                                   enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=seq.size(1))
        out = out.float()
        mask = attention_mask.unsqueeze(-1).float()
        mean_pool = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        max_pool = out.masked_fill(mask == 0, -1e4).max(1).values
        return self.head(self.drop(torch.cat([mean_pool, max_pool], dim=1)))


MODEL_CLASSES = {"indobert": IndoBERTClassifier, "indobert_bilstm": IndoBERTBiLSTM}

# %% [markdown]
# ## 8. Training

# %%
def to_device(batch):
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def predict_proba(model, loader):
    model.eval()
    probs, labels = [], []
    for b in loader:
        labels.append(b.pop("labels"))
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=USE_AMP):
            logits = model(**to_device(b))
        probs.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu())
    return torch.cat(labels).numpy(), torch.cat(probs).numpy()


def train_model(key, loaders=None, epochs=EPOCHS, lr_bert=LR_BERT, lr_head=LR_HEAD,
                accum=None, model_kwargs=None, save_ckpt=True, early_stop=True):
    model_kwargs = model_kwargs or {}
    tr_loader, va_loader = loaders if loaders is not None else (train_loader, val_loader)
    grad_accum = accum if accum is not None else ACCUM
    ckpt, hist_path = f"{OUT_DIR}/{key}.pt", f"{OUT_DIR}/{key}_history.json"
    cfg_path = f"{OUT_DIR}/{key}_config.json"
    run_cfg = {"lr_bert": lr_bert, "lr_head": lr_head, "accum": grad_accum, **model_kwargs}

    set_seed(SEED)
    model = MODEL_CLASSES[key](MODEL_NAME, **model_kwargs).to(device)
    if save_ckpt and SKIP_IF_TRAINED and os.path.exists(ckpt) and os.path.exists(hist_path):
        saved_cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else run_cfg
        if saved_cfg == run_cfg:
            print(f"Memuat checkpoint {ckpt}")
            model.load_state_dict(torch.load(ckpt, map_location=device))
            return model, json.load(open(hist_path))

    bert_ids = {id(p) for p in model.bert.parameters()}
    optimizer = torch.optim.AdamW([
        {"params": list(model.bert.parameters()), "lr": lr_bert},
        {"params": [p for p in model.parameters() if id(p) not in bert_ids], "lr": lr_head},
    ], weight_decay=0.01)
    total_steps = math.ceil(len(tr_loader) / grad_accum) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    loss_fn = nn.CrossEntropyLoss()

    history, best_score, best_rec, bad_epochs = [], -1.0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        running, t0 = 0.0, time.time()
        optimizer.zero_grad()
        for step, b in enumerate(tr_loader, 1):
            y = b.pop("labels").to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=USE_AMP):
                logits = model(**to_device(b))
            loss = loss_fn(logits.float(), y) / grad_accum
            scaler.scale(loss).backward()
            if step % grad_accum == 0 or step == len(tr_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer); scaler.update(); scheduler.step()
                optimizer.zero_grad()
            running += loss.item() * grad_accum
            if step % 200 == 0 or step == len(tr_loader):
                el = time.time() - t0
                print(f"epoch {epoch} | {step}/{len(tr_loader)} | loss {running / step:.4f} | "
                      f"{el / 60:.1f} mnt, sisa ~{el / step * (len(tr_loader) - step) / 60:.1f} mnt")

        y_val, p_val = predict_proba(model, va_loader)
        pred_val = (p_val >= 0.5).astype(int)
        rec = {
            "epoch": epoch,
            "train_loss": running / len(tr_loader),
            "val_acc": accuracy_score(y_val, pred_val),
            "val_f1": f1_score(y_val, pred_val, average="macro"),
            "val_f1_hoaks": f1_score(y_val, pred_val, pos_label=0),
        }
        history.append(rec)
        print(f"Epoch {epoch}: loss={rec['train_loss']:.4f} val_acc={rec['val_acc']:.4f} "
              f"val_f1_macro={rec['val_f1']:.4f} val_f1_hoaks={rec['val_f1_hoaks']:.4f}")

        if rec["val_f1"] > best_score:
            best_score, best_rec, bad_epochs = rec["val_f1"], rec, 0
            if save_ckpt:
                torch.save(model.state_dict(), ckpt)
        else:
            bad_epochs += 1
            if early_stop and bad_epochs >= PATIENCE:
                print("Early stopping")
                break

    if save_ckpt:
        json.dump(history, open(hist_path, "w"), indent=2)
        json.dump(run_cfg, open(cfg_path, "w"), indent=2)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        return model, history

    del model, optimizer, scheduler, scaler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_rec, history


def run(key, name, batch_size=BATCH_SIZE, max_len=MAX_LEN, lr_bert=LR_BERT, model_kwargs=None):
    tr_l, va_l, te_l, ac = make_loaders(train_df, val_df, test_df, batch_size=batch_size, max_len=max_len)
    model, HISTORIES[name] = train_model(key, loaders=(tr_l, va_l), lr_bert=lr_bert,
                                         accum=ac, model_kwargs=model_kwargs, save_ckpt=True)
    y, p = predict_proba(model, te_l)
    evaluate(name, y, (p >= 0.5).astype(int), p)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# %% [markdown]
# ## 9. IndoBERT

# %%
run("indobert", "IndoBERT")

# %% [markdown]
# ## 10. Tuning Hyperparameter E3 (IndoBERT + BiLSTM)

# %%
def stratified_subset(df, n_max, seed=SEED):
    if n_max is None or n_max >= len(df):
        return df
    frac = n_max / len(df)
    sub = df.groupby(["label", "source"], group_keys=False).sample(frac=frac, random_state=seed)
    return sub.sample(frac=1, random_state=seed).reset_index(drop=True)


def build_tuning_candidates():
    if TUNE_FULL_GRID:
        keys = ["lr_bert", "batch_size", "max_len", "lstm_hidden", "dropout"]
        return [dict(zip(keys, vals)) for vals in itertools.product(*(TUNE_SPACE[k] for k in keys))]
    base = {"lr_bert": 2e-5, "batch_size": 32, "max_len": 256, "lstm_hidden": 256, "dropout": 0.3}
    cands = [
        {**base, "lr_bert": 1e-5},
        dict(base),
        {**base, "lr_bert": 3e-5},
        {**base, "lr_bert": 5e-5},
        {**base, "batch_size": 16},
        {**base, "max_len": 128},
        {**base, "lstm_hidden": 128},
        {**base, "dropout": 0.1},
        {**base, "lr_bert": 3e-5, "batch_size": 16},
        {**base, "lr_bert": 3e-5, "lstm_hidden": 128, "dropout": 0.1},
    ]
    return cands


BEST_BILSTM_CFG = {"lr_bert": LR_BERT, "batch_size": BATCH_SIZE, "max_len": MAX_LEN, "lstm_hidden": 256, "dropout": 0.3}
GRID_PATH = f"{OUT_DIR}/grid_search_results.csv"

if RUN_TUNING_E3:
    candidates = build_tuning_candidates()
    tune_tr_df = stratified_subset(train_df, TUNE_MAX_SAMPLES)
    tune_va_df = stratified_subset(val_df, max(2000, TUNE_MAX_SAMPLES // 4) if TUNE_MAX_SAMPLES else None)
    cols = ["lr_bert", "batch_size", "max_len", "lstm_hidden", "dropout"]
    done_rows = (pd.read_csv(GRID_PATH).drop(columns="peringkat", errors="ignore").to_dict("records")
                 if (SKIP_IF_TRAINED and os.path.exists(GRID_PATH)) else [])
    done_keys = {tuple(float(r[k]) if k in ("lr_bert", "dropout") else int(r[k]) for k in cols) for r in done_rows}

    print(f"Tuning E3: {len(candidates)} kandidat | train={len(tune_tr_df)} val={len(tune_va_df)} epoch={TUNE_EPOCHS}")
    for idx, cfg in enumerate(candidates, 1):
        sig = tuple(float(cfg[k]) if k in ("lr_bert", "dropout") else int(cfg[k]) for k in cols)
        if sig in done_keys:
            print(f"[{idx}/{len(candidates)}] Lewati (sudah ada): {cfg}")
            continue
        print(f"[{idx}/{len(candidates)}] Uji {cfg}")
        tr_l, va_l, _, ac = make_loaders(tune_tr_df, tune_va_df, batch_size=cfg["batch_size"], max_len=cfg["max_len"])
        best_rec, _ = train_model(
            "indobert_bilstm", loaders=(tr_l, va_l), epochs=TUNE_EPOCHS, lr_bert=cfg["lr_bert"],
            accum=ac, model_kwargs={"lstm_hidden": cfg["lstm_hidden"], "dropout": cfg["dropout"]},
            save_ckpt=False, early_stop=False,
        )
        done_rows.append({
            **cfg,
            "val_f1_macro": round(best_rec["val_f1"], 4),
            "val_acc": round(best_rec["val_acc"], 4),
            "val_f1_hoaks": round(best_rec["val_f1_hoaks"], 4),
        })
        grid_df = (pd.DataFrame(done_rows).drop(columns="peringkat", errors="ignore")
                   .sort_values("val_f1_macro", ascending=False).reset_index(drop=True))
        grid_df.insert(0, "peringkat", range(1, len(grid_df) + 1))
        grid_df.to_csv(GRID_PATH, index=False)

    grid_df = pd.read_csv(GRID_PATH).sort_values("val_f1_macro", ascending=False).reset_index(drop=True)
    show(grid_df.head(5))
    top = grid_df.iloc[0]
    BEST_BILSTM_CFG = {
        "lr_bert": float(top["lr_bert"]),
        "batch_size": int(top["batch_size"]),
        "max_len": int(top["max_len"]),
        "lstm_hidden": int(top["lstm_hidden"]),
        "dropout": float(top["dropout"]),
    }
    print("Konfigurasi terbaik E3:", BEST_BILSTM_CFG)

# %% [markdown]
# ## 11. IndoBERT + BiLSTM

# %%
run("indobert_bilstm", "IndoBERT + BiLSTM",
    batch_size=BEST_BILSTM_CFG["batch_size"],
    max_len=BEST_BILSTM_CFG["max_len"],
    lr_bert=BEST_BILSTM_CFG["lr_bert"],
    model_kwargs={"lstm_hidden": BEST_BILSTM_CFG["lstm_hidden"], "dropout": BEST_BILSTM_CFG["dropout"]})

# %% [markdown]
# ## 12. Perbandingan

# %%
res = pd.DataFrame(RESULTS).T.round(4)
res.to_csv(f"{OUT_DIR}/perbandingan_model.csv")
show(res)

metrics = ["accuracy", "precision", "recall", "f1"]
fig, ax = plt.subplots(figsize=(9, 4))
res[metrics].plot.bar(ax=ax, width=0.8)
ax.set_ylim(max(0, res[metrics].values.min() - 0.05), 1.0)
ax.set_ylabel("Skor (test)"); ax.legend(loc="lower right")
plt.xticks(rotation=15, ha="right")
show_plot(f"{OUT_DIR}/perbandingan_model.png")

per_src = pd.DataFrame(PER_SOURCE)
per_src.insert(0, "n_test", test_df.source.value_counts())
per_src.insert(1, "persen_hoaks", (test_df.assign(is_hoaks=test_df.label == 0).groupby("source").is_hoaks.mean() * 100).round(1))
per_src.to_csv(f"{OUT_DIR}/akurasi_per_sumber.csv")
show(per_src)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
for name, h in HISTORIES.items():
    h = pd.DataFrame(h)
    axes[0].plot(h.epoch, h.train_loss, marker="o", label=name)
    axes[1].plot(h.epoch, h.val_f1, marker="o", label=name)
axes[0].set_title("Train loss"); axes[1].set_title("Macro-F1 validation")
for a in axes:
    a.set_xlabel("Epoch"); a.legend(); a.grid(alpha=0.3)
show_plot(f"{OUT_DIR}/kurva_training.png")

# %% [markdown]
# ## 13. Prediksi teks baru

# %%
def bersihkan(t):
    t = re.sub(r"https?://\S+|www\.\S+", " ", str(t))
    t = re.sub(r"[@#]\w+", " ", t).lower()
    return re.sub(r"\s+", " ", t).strip()


best_name = max(["IndoBERT", "IndoBERT + BiLSTM"], key=lambda n: RESULTS[n]["f1_macro"])
best_key = {"IndoBERT": "indobert", "IndoBERT + BiLSTM": "indobert_bilstm"}[best_name]
best_kwargs = ({"lstm_hidden": BEST_BILSTM_CFG["lstm_hidden"], "dropout": BEST_BILSTM_CFG["dropout"]}
               if best_key == "indobert_bilstm" else {})
best_max_len = BEST_BILSTM_CFG["max_len"] if best_key == "indobert_bilstm" else MAX_LEN
best_model = MODEL_CLASSES[best_key](MODEL_NAME, **best_kwargs).to(device)
best_model.load_state_dict(torch.load(f"{OUT_DIR}/{best_key}.pt", map_location=device))
print("Model:", best_name)


def prediksi(teks_list):
    df = pd.DataFrame({"text": [bersihkan(t) for t in teks_list], "label": 0})
    _, p = predict_proba(best_model, make_infer_loader(df, max_len=best_max_len))
    for t, prob in zip(teks_list, p):
        print(f"[{'VALID' if prob >= 0.5 else 'HOAKS'} | {prob:.3f}] {t[:120]}")


prediksi([
    "Pesan berantai: minum air kelapa dicampur garam bisa menyembuhkan covid dalam 1 hari, sebarkan!",
    "Bank Indonesia mempertahankan suku bunga acuan sebesar 6 persen dalam rapat dewan gubernur bulan ini.",
])
