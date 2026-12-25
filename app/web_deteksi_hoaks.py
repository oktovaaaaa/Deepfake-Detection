"""
Web Prototipe Deteksi Berita Hoaks Indonesia (IndoBERT + BiLSTM).
Memanggil langsung model terbaik (indobert_bilstm.pt) di server.

Jalankan di server:
    cd ~/projects/deteksi-hoaks
    .venv/bin/python -m uvicorn app.web_deteksi_hoaks:app --host 0.0.0.0 --port 8001
"""
import json
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from transformers import AutoModel, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULT_DIR = ROOT_DIR / "training" / "hasil_training"
CKPT_PATH = Path(os.environ.get("HOAKS_CKPT", str(RESULT_DIR / "indobert_bilstm.pt")))
CFG_PATH = Path(os.environ.get("HOAKS_CFG", str(RESULT_DIR / "indobert_bilstm_config.json")))
MODEL_NAME = "indobenchmark/indobert-base-p1"
MAX_LEN = 256

# ---------------------------------------------------------------- pembersihan (identik dengan training/gabung_dataset.py)
MEDIA = (
    r"(cnn\s*indonesia|cnnindonesia(\.com)?|kompas(\.com|\.id|\s*tv)?|tempo(\.co)?|antara(news)?(\.com)?|"
    r"detik(\.com|com|news|health|finance|inet)?|liputan\s*6(\.com)?|tribun(news)?(\.com)?|okezone|"
    r"kumparan|tirto(\.id)?|turn\s*back\s*hoa[xk]s?(\.id)?|mafindo|kominfo|komdigi|snopes(\.com)?)"
)
DATELINE = re.compile(r"^\s*[A-Za-z .]{0,30}[,(]\s*" + MEDIA + r"\s*\)?\s*[-–—]+\s*", re.I)
BODY_DATELINE = re.compile(
    r"(^|\.\s+)(?:[A-Z][\w.]{1,15}\s*,\s*)?[A-Z][A-Za-z ]{1,25}"
    r"(?:\s*,\s*[A-Za-z][\w .]{1,20}?|\s*\([^)]{1,25}\))?\s*[-–—]{1,3}\s+"
)
LEAD_LABEL = re.compile(
    r"(^|\.\s+)\s*(keliru|fitnah|salah|sesat|menyesatkan|hoaks?|hoax|disinformasi|"
    r"misinformasi|benar|cek fakta)\s*[:,!\-–]\s*",
    re.I,
)
TAG = re.compile(
    r"\[(salah|hoaks?|hoax|disinformasi|misinformasi|klarifikasi|fitnah|benar|valid)[^\]]*\]", re.I
)
FACTCHECK = re.compile(
    r"(hoaks|hoax|hoaxs|disinformasi|misinformasi|cek\s*fakta|periksa\s*fakta|faktanya|"
    r"penelusuran|menyesatkan|tidak\s+benar|klaim\s+tersebut|klarifikasi|"
    r"dilansir|baca\s+juga|simak\s+juga|referensi\s*:)",
    re.I,
)
URL = re.compile(r"https?://\S+|www\.\S+|\S+\.(com|id|co|net|org)\S*", re.I)
ID_WORDS = {
    "yang", "dan", "di", "ini", "itu", "dengan", "untuk", "tidak", "dari", "dalam", "akan", "ada",
    "kita", "saya", "pada", "juga", "karena", "sudah", "bisa", "atau", "mereka", "kami", "jadi",
    "oleh", "tersebut",
}
EN_WORDS = {
    "the", "and", "is", "are", "of", "to", "in", "that", "this", "it", "for", "with", "was",
    "they", "have", "be", "on", "not", "you", "from", "by", "an", "what", "their", "all",
}


def clean_text(t: str) -> str:
    t = str(t)
    t = TAG.sub(" ", t)
    t = DATELINE.sub("", t)
    t = BODY_DATELINE.sub(r"\1", t)
    t = LEAD_LABEL.sub(r"\1", t)
    t = re.sub(r"gambas\s*:?\s*video\s*\w*", " ", t, flags=re.I)
    t = URL.sub(" ", t)
    t = re.sub(r"[@#]\w+", " ", t)
    sents = re.split(r"(?<=[.!?\n])\s+", t)
    t = " ".join(s for s in sents if not FACTCHECK.search(s))
    t = re.sub(MEDIA, " ", t, flags=re.I)
    t = t.lower()
    t = re.sub(r"[^\w\s.,!?'\"%-]", " ", t)
    t = re.sub(r"\s+", " ", t).strip(" .")
    return t


def is_indonesian(t: str) -> bool:
    w = t.split()
    return sum(x in ID_WORDS for x in w) >= sum(x in EN_WORDS for x in w)


# ---------------------------------------------------------------- arsitektur model
class IndoBERTBiLSTM(nn.Module):
    def __init__(self, model_name: str, lstm_hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.lstm = nn.LSTM(
            self.bert.config.hidden_size, lstm_hidden, batch_first=True, bidirectional=True
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(lstm_hidden * 4, 2)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, inputs_embeds=None):
        if inputs_embeds is not None:
            seq = self.bert(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            ).last_hidden_state
        else:
            seq = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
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


# ---------------------------------------------------------------- state aplikasi
STATE = {
    "model": None,
    "tokenizer": None,
    "device": None,
    "config": {},
    "loaded_at": None,
}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {}
    if CFG_PATH.exists():
        cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    if not CKPT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint model tidak ditemukan: {CKPT_PATH}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = IndoBERTBiLSTM(
        MODEL_NAME,
        lstm_hidden=int(cfg.get("lstm_hidden", 256)),
        dropout=float(cfg.get("dropout", 0.1)),
    ).to(device)
    model.load_state_dict(torch.load(CKPT_PATH, map_location=device, weights_only=True))
    model.eval()

    STATE["model"] = model
    STATE["tokenizer"] = tokenizer
    STATE["device"] = device
    STATE["config"] = cfg
    STATE["loaded_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[READY] IndoBERT+BiLSTM dimuat di {device} dari {CKPT_PATH}")
    yield
    STATE["model"] = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(title="Deteksi Hoaks Indonesia — IndoBERT + BiLSTM", lifespan=lifespan)


# ---------------------------------------------------------------- schema request
class PredictRequest(BaseModel):
    title: str = Field(default="", description="Judul berita (opsional)")
    text: str = Field(..., min_length=1, description="Isi / narasi berita")
    use_cleaning: bool = Field(default=True, description="Terapkan pembersihan teks sesuai training")
    explain: bool = Field(default=True, description="Hitung 6 kata paling berpengaruh")
    true_label: Optional[int] = Field(default=None, description="Label sebenarnya: 0=hoaks, 1=valid")


class BatchItem(BaseModel):
    text: str
    true_label: Optional[int] = None


class BatchRequest(BaseModel):
    items: List[BatchItem]
    use_cleaning: bool = True


# ---------------------------------------------------------------- fungsi inferensi
def run_inference(raw_text: str, use_cleaning: bool = True, explain: bool = False):
    model = STATE["model"]
    tokenizer = STATE["tokenizer"]
    device = STATE["device"]
    use_amp = device.type == "cuda"

    cleaned = clean_text(raw_text) if use_cleaning else re.sub(r"\s+", " ", raw_text).strip().lower()
    warnings = []
    used_text = cleaned
    if not used_text:
        used_text = re.sub(r"\s+", " ", raw_text).strip().lower()
        warnings.append("Teks setelah pembersihan kosong (kemungkinan berisi kalimat cek-fakta); memakai teks asli.")

    word_count = len(used_text.split())
    if word_count < 5:
        warnings.append("Teks sangat pendek (< 5 kata); prediksi mungkin kurang stabil.")
    if word_count >= 5 and not is_indonesian(used_text):
        warnings.append("Teks terdeteksi dominan non-bahasa Indonesia; model dilatih pada berita berbahasa Indonesia.")

    enc = tokenizer(
        [used_text], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt"
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    token_type_ids = enc.get("token_type_ids")
    if token_type_ids is not None:
        token_type_ids = token_type_ids.to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )
        probs = torch.softmax(logits.float(), dim=-1)[0].cpu().tolist()
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Konvensi label: 0 = hoaks, 1 = valid
    prob_hoaks = float(probs[0])
    prob_valid = float(probs[1])
    pred_label = 1 if prob_valid >= 0.5 else 0
    confidence = max(prob_hoaks, prob_valid)

    if confidence >= 0.90:
        conf_level = "Tinggi"
    elif confidence >= 0.70:
        conf_level = "Sedang"
    else:
        conf_level = "Rendah (Perlu Verifikasi Manual)"

    top_tokens = []
    if explain:
        try:
            top_tokens = compute_token_saliency(
                model, tokenizer, input_ids, attention_mask, token_type_ids, pred_label
            )
        except Exception:
            top_tokens = []

    return {
        "prediction": pred_label,
        "label_text": "VALID" if pred_label == 1 else "HOAKS",
        "prob_hoaks": round(prob_hoaks, 4),
        "prob_valid": round(prob_valid, 4),
        "confidence": round(confidence, 4),
        "confidence_level": conf_level,
        "latency_ms": latency_ms,
        "word_count": word_count,
        "cleaned_text": used_text,
        "warnings": warnings,
        "top_tokens": top_tokens,
    }


def compute_token_saliency(model, tokenizer, input_ids, attention_mask, token_type_ids, target_class: int):
    model.zero_grad(set_to_none=True)
    emb_layer = model.bert.embeddings.word_embeddings
    with torch.no_grad():
        raw_emb = emb_layer(input_ids)
    inputs_embeds = raw_emb.detach().clone().requires_grad_(True)

    # cuDNN RNN backward butuh mode train khusus untuk LSTM saja (dropout tetap dimatikan)
    was_training = model.training
    model.eval()
    model.lstm.train()
    try:
        logits = model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        score = logits[0, target_class]
        score.backward()
        grads = inputs_embeds.grad[0]
        sal = (grads * inputs_embeds[0]).norm(dim=-1).detach().cpu().tolist()
    finally:
        model.lstm.eval()
        if was_training:
            model.train()
        model.zero_grad(set_to_none=True)

    tokens = tokenizer.convert_ids_to_tokens(input_ids[0].cpu().tolist())
    # Gabungkan subword WordPiece (##)
    words = []
    for tok, sc in zip(tokens, sal):
        if tok in ("[CLS]", "[SEP]", "[PAD]"):
            continue
        if tok.startswith("##") and words:
            words[-1][0] += tok[2:]
            words[-1][1] += sc
        else:
            words.append([tok, sc])

    merged = {}
    for w, sc in words:
        w_clean = re.sub(r"[^\w]", "", w)
        if len(w_clean) < 3 or w_clean.isdigit():
            continue
        merged[w_clean] = max(merged.get(w_clean, 0.0), sc)

    ranked = sorted(merged.items(), key=lambda x: x[1], reverse=True)[:6]
    max_sc = ranked[0][1] if ranked else 1.0
    return [{"token": k, "score": round(v / max(max_sc, 1e-8), 3)} for k, v in ranked]


# ---------------------------------------------------------------- endpoints API
@app.get("/api/health")
def health():
    dev = STATE["device"]
    gpu_name = torch.cuda.get_device_name(0) if dev and dev.type == "cuda" else "CPU"
    return {
        "status": "ok" if STATE["model"] is not None else "loading",
        "model": "IndoBERT + BiLSTM (Terbaik E3)",
        "checkpoint": CKPT_PATH.name,
        "device": gpu_name,
        "config": STATE["config"],
        "metrics_test": {
            "macro_f1": 0.9751,
            "accuracy": 0.9751,
            "f1_hoaks": 0.9745,
            "roc_auc": 0.9956,
        },
        "loaded_at": STATE["loaded_at"],
    }


@app.post("/api/predict")
def predict(req: PredictRequest):
    if STATE["model"] is None:
        raise HTTPException(status_code=503, detail="Model belum selesai dimuat.")
    combined = f"{req.title.strip()}. {req.text.strip()}" if req.title.strip() else req.text.strip()
    res = run_inference(combined, use_cleaning=req.use_cleaning, explain=req.explain)
    if req.true_label in (0, 1):
        res["true_label"] = req.true_label
        res["is_correct"] = bool(res["prediction"] == req.true_label)
    return res


@app.post("/api/predict-batch")
def predict_batch(req: BatchRequest):
    if STATE["model"] is None:
        raise HTTPException(status_code=503, detail="Model belum selesai dimuat.")
    if len(req.items) > 200:
        raise HTTPException(status_code=400, detail="Maksimal 200 teks per batch.")

    results = []
    total_labeled = 0
    correct = 0
    tp = fp = fn = tn = 0
    for idx, item in enumerate(req.items, 1):
        if not item.text.strip():
            continue
        r = run_inference(item.text.strip(), use_cleaning=req.use_cleaning, explain=False)
        entry = {
            "no": idx,
            "snippet": item.text.strip()[:120],
            "prediction": r["prediction"],
            "label_text": r["label_text"],
            "prob_hoaks": r["prob_hoaks"],
            "prob_valid": r["prob_valid"],
            "latency_ms": r["latency_ms"],
        }
        if item.true_label in (0, 1):
            total_labeled += 1
            is_ok = r["prediction"] == item.true_label
            entry["true_label"] = item.true_label
            entry["true_text"] = "VALID" if item.true_label == 1 else "HOAKS"
            entry["is_correct"] = is_ok
            if is_ok:
                correct += 1
            # positif = hoaks (0)
            if item.true_label == 0 and r["prediction"] == 0:
                tp += 1
            elif item.true_label == 1 and r["prediction"] == 0:
                fp += 1
            elif item.true_label == 0 and r["prediction"] == 1:
                fn += 1
            else:
                tn += 1
        results.append(entry)

    summary = {"total": len(results), "labeled": total_labeled}
    if total_labeled > 0:
        acc = correct / total_labeled
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1h = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        summary.update(
            {
                "correct": correct,
                "accuracy": round(acc, 4),
                "precision_hoaks": round(prec, 4),
                "recall_hoaks": round(rec, 4),
                "f1_hoaks": round(f1h, 4),
                "tp_hoaks": tp,
                "fp": fp,
                "fn": fn,
                "tn_valid": tn,
            }
        )
    return {"summary": summary, "results": results}


# ---------------------------------------------------------------- antarmuka web (SPA)
HTML_PAGE = """<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Deteksi Berita Hoaks Indonesia — IndoBERT + BiLSTM</title>
<style>
  :root {
    --bg: #f4f6f9; --card: #ffffff; --text: #1e293b; --muted: #64748b;
    --border: #e2e8f0; --primary: #1d4ed8; --primary-h: #1e40af;
    --hoaks: #dc2626; --hoaks-bg: #fef2f2; --valid: #15803d; --valid-bg: #f0fdf4;
    --warn: #b45309; --warn-bg: #fffbeb;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }
  header { background: linear-gradient(135deg, #0f172a, #1e3a8a); color: #fff; padding: 20px 24px; }
  header .wrap { max-width: 1080px; margin: 0 auto; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; }
  header h1 { margin: 0; font-size: 20px; font-weight: 700; }
  header p { margin: 4px 0 0; font-size: 13px; color: #cbd5e1; }
  .pill { background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.25); padding: 6px 12px; border-radius: 999px; font-size: 12px; }
  main { max-width: 1080px; margin: 22px auto; padding: 0 16px 40px; }
  .tabs { display: flex; gap: 8px; margin-bottom: 16px; }
  .tab { border: 1px solid var(--border); background: var(--card); padding: 10px 18px; border-radius: 10px; cursor: pointer; font-weight: 600; color: var(--muted); }
  .tab.active { background: var(--primary); color: #fff; border-color: var(--primary); }
  .grid { display: grid; grid-template-columns: 1.25fr 1fr; gap: 18px; }
  @media (max-width: 840px) { .grid { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px 20px; box-shadow: 0 1px 3px rgba(15,23,42,0.04); }
  .card h2 { margin: 0 0 12px; font-size: 16px; }
  label { display: block; font-size: 13px; font-weight: 600; margin: 10px 0 5px; color: #334155; }
  input[type=text], textarea, select {
    width: 100%; border: 1px solid #cbd5e1; border-radius: 9px; padding: 10px 12px;
    font-family: inherit; font-size: 14px; background: #fff;
  }
  textarea { min-height: 150px; resize: vertical; }
  input:focus, textarea:focus, select:focus { outline: none; border-color: var(--primary); box-shadow: 0 0 0 3px rgba(29,78,216,0.12); }
  .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 12px; }
  .btn { border: none; border-radius: 9px; padding: 10px 16px; font-weight: 600; font-size: 14px; cursor: pointer; }
  .btn-primary { background: var(--primary); color: #fff; }
  .btn-primary:hover { background: var(--primary-h); }
  .btn-primary:disabled { opacity: 0.6; cursor: wait; }
  .btn-ghost { background: #f1f5f9; color: #334155; }
  .btn-ghost:hover { background: #e2e8f0; }
  .chk { display: inline-flex; align-items: center; gap: 6px; font-size: 13px; font-weight: 500; margin: 0; cursor: pointer; }
  .badge { display: inline-block; padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 15px; letter-spacing: 0.3px; }
  .badge.hoaks { background: var(--hoaks-bg); color: var(--hoaks); border: 1px solid #fecaca; }
  .badge.valid { background: var(--valid-bg); color: var(--valid); border: 1px solid #bbf7d0; }
  .bar-wrap { margin: 12px 0; }
  .bar-label { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 4px; }
  .bar { height: 10px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }
  .bar-fill.hoaks { height: 100%; background: var(--hoaks); transition: width 0.3s; }
  .bar-fill.valid { height: 100%; background: var(--valid); transition: width 0.3s; }
  .meta { display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; margin-top: 12px; font-size: 12.5px; }
  .meta div { background: #f8fafc; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }
  .meta b { display: block; color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; }
  .warn { background: var(--warn-bg); color: var(--warn); border: 1px solid #fde68a; padding: 8px 11px; border-radius: 8px; font-size: 12.5px; margin-top: 10px; }
  .tokens { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
  .tok { background: #eff6ff; color: #1e40af; border: 1px solid #bfdbfe; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; }
  .clean-box { background: #f8fafc; border: 1px dashed #cbd5e1; padding: 8px 10px; border-radius: 8px; font-size: 12px; color: #475569; max-height: 90px; overflow-y: auto; margin-top: 6px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 10px; }
  th, td { border-bottom: 1px solid var(--border); padding: 8px 10px; text-align: left; vertical-align: top; }
  th { background: #f8fafc; font-weight: 600; color: #475569; }
  .ok { color: var(--valid); font-weight: 700; }
  .err { color: var(--hoaks); font-weight: 700; }
  .hidden { display: none; }
  .stats { display: flex; flex-wrap: wrap; gap: 10px; margin: 10px 0; }
  .stat { background: #f8fafc; border: 1px solid var(--border); border-radius: 10px; padding: 8px 14px; font-size: 13px; }
  .stat b { font-size: 16px; display: block; }
</style>
</head>
<body>
<header>
  <div class="wrap">
    <div>
      <h1>Deteksi Berita Hoaks Indonesia</h1>
      <p>Kelompok 07 — Model Terbaik IndoBERT + BiLSTM (Macro-F1 Uji: 0,9751)</p>
    </div>
    <div id="server-status" class="pill">Memeriksa server...</div>
  </div>
</header>

<main>
  <div class="tabs">
    <button class="tab active" onclick="switchTab('single', this)">Cek & Validasi Teks</button>
    <button class="tab" onclick="switchTab('batch', this)">Validasi Massal (CSV / Banyak Baris)</button>
  </div>

  <!-- TAB 1: SINGLE -->
  <section id="tab-single">
    <div class="grid">
      <div class="card">
        <h2>Input Berita untuk Diuji</h2>
        <label for="in-title">Judul Berita (opsional)</label>
        <input id="in-title" type="text" placeholder="Contoh: Pemerintah mengumumkan kebijakan baru subsidi BBM">

        <label for="in-text">Isi / Narasi Berita</label>
        <textarea id="in-text" placeholder="Tempelkan teks berita atau klaim berbahasa Indonesia di sini..."></textarea>

        <div class="row">
          <div style="flex:1; min-width:190px;">
            <label for="in-true" style="margin-top:0">Label Sebenarnya (opsional, untuk validasi)</label>
            <select id="in-true">
              <option value="">— Belum tahu (hanya prediksi) —</option>
              <option value="0">Hoaks (0)</option>
              <option value="1">Valid / Fakta (1)</option>
            </select>
          </div>
        </div>

        <div class="row">
          <label class="chk"><input id="chk-clean" type="checkbox" checked> Pembersihan teks sesuai training</label>
          <label class="chk"><input id="chk-explain" type="checkbox" checked> Tampilkan kata berpengaruh</label>
        </div>

        <div class="row">
          <button id="btn-predict" class="btn btn-primary" onclick="doPredict()">Deteksi Sekarang</button>
          <button class="btn btn-ghost" onclick="fillSample('hoaks')">Contoh Hoaks</button>
          <button class="btn btn-ghost" onclick="fillSample('valid')">Contoh Valid</button>
          <button class="btn btn-ghost" onclick="clearForm()">Reset</button>
        </div>
      </div>

      <div class="card">
        <h2>Hasil Prediksi Model</h2>
        <div id="res-empty" style="color:var(--muted); font-size:14px; padding:18px 0;">
          Masukkan teks berita di sebelah kiri lalu klik <b>Deteksi Sekarang</b> untuk memanggil model <b>IndoBERT + BiLSTM</b> di server.
        </div>
        <div id="res-box" class="hidden">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap;">
            <span id="res-badge" class="badge"></span>
            <span id="res-match" style="font-size:13px;"></span>
          </div>

          <div class="bar-wrap">
            <div class="bar-label"><span>Probabilitas <b>Hoaks (0)</b></span><span id="p-hoaks-txt">0%</span></div>
            <div class="bar"><div id="p-hoaks-bar" class="bar-fill hoaks" style="width:0%"></div></div>
          </div>
          <div class="bar-wrap">
            <div class="bar-label"><span>Probabilitas <b>Valid (1)</b></span><span id="p-valid-txt">0%</span></div>
            <div class="bar"><div id="p-valid-bar" class="bar-fill valid" style="width:0%"></div></div>
          </div>

          <div class="meta">
            <div><b>Tingkat Keyakinan</b><span id="m-conf">-</span></div>
            <div><b>Latensi Server</b><span id="m-lat">-</span></div>
            <div><b>Jumlah Kata</b><span id="m-words">-</span></div>
            <div><b>Model Aktif</b><span>IndoBERT + BiLSTM</span></div>
          </div>

          <div id="res-warnings"></div>

          <div id="tok-wrap" class="hidden" style="margin-top:12px;">
            <div style="font-size:12.5px; font-weight:600; color:#475569;">Kata Paling Berpengaruh (Grad × Embedding):</div>
            <div id="res-tokens" class="tokens"></div>
          </div>

          <div style="margin-top:12px;">
            <div style="font-size:12px; font-weight:600; color:#475569;">Teks yang masuk ke model:</div>
            <div id="res-clean" class="clean-box"></div>
          </div>
        </div>
      </div>
    </div>

    <div class="card" style="margin-top:18px;">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
        <h2 style="margin:0;">Riwayat Validasi Sesi Ini</h2>
        <div id="hist-stats" style="font-size:13px; color:var(--muted);">Belum ada pengujian.</div>
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead><tr><th>#</th><th>Cuplikan Teks</th><th>Prediksi</th><th>P(Hoaks)</th><th>Label Asli</th><th>Validasi</th><th>Latensi</th></tr></thead>
          <tbody id="hist-body"><tr><td colspan="7" style="color:var(--muted); text-align:center;">Riwayat akan muncul di sini setelah pengujian.</td></tr></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 2: BATCH -->
  <section id="tab-batch" class="hidden">
    <div class="card">
      <h2>Validasi Massal (Upload CSV atau Tempel Banyak Baris)</h2>
      <p style="font-size:13px; color:var(--muted); margin-top:0;">
        Unggah file CSV dengan kolom <code>text</code> (dan opsional kolom <code>label</code>: <code>0</code>=Hoaks, <code>1</code>=Valid),
        atau ketik satu teks per baris di kotak bawah (format opsional: <code>0|teks hoaks...</code> atau <code>1|teks valid...</code>). Maksimal 200 baris.
      </p>
      <div class="row" style="margin-top:6px;">
        <input id="csv-file" type="file" accept=".csv" onchange="loadCsvFile(this)">
      </div>
      <label for="batch-input">Daftar Teks (satu baris per berita)</label>
      <textarea id="batch-input" placeholder="0|Beredar pesan berantai bahwa air garam panas bisa menyembuhkan semua penyakit dalam 1 hari.&#10;1|Bank Indonesia mempertahankan suku bunga acuan sebesar 6 persen berdasarkan hasil rapat dewan gubernur bulan ini."></textarea>
      <div class="row">
        <button id="btn-batch" class="btn btn-primary" onclick="doBatch()">Jalankan Validasi Massal</button>
        <label class="chk"><input id="chk-batch-clean" type="checkbox" checked> Pembersihan teks sesuai training</label>
      </div>

      <div id="batch-summary" class="stats hidden"></div>
      <div style="overflow-x:auto;">
        <table id="batch-table" class="hidden">
          <thead><tr><th>#</th><th>Cuplikan Teks</th><th>Prediksi</th><th>P(Hoaks)</th><th>Label Asli</th><th>Status</th><th>Latensi</th></tr></thead>
          <tbody id="batch-body"></tbody>
        </table>
      </div>
    </div>
  </section>
</main>

<script>
const historyRows = [];

async function checkHealth() {
  try {
    const r = await fetch('/api/health');
    const d = await r.json();
    document.getElementById('server-status').textContent = `Online • ${d.device} • ${d.checkpoint}`;
  } catch (e) {
    document.getElementById('server-status').textContent = 'Server tidak terjangkau';
  }
}
checkHealth();

function switchTab(name, el) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  el.classList.add('active');
  document.getElementById('tab-single').classList.toggle('hidden', name !== 'single');
  document.getElementById('tab-batch').classList.toggle('hidden', name !== 'batch');
}

function fillSample(kind) {
  if (kind === 'hoaks') {
    document.getElementById('in-title').value = 'Beredar pesan bantuan uang tunai Rp 5 juta untuk semua pemilik rekening';
    document.getElementById('in-text').value = 'Beredar sebuah unggahan di media sosial yang menyebutkan pemerintah membagikan bantuan dana langsung sebesar lima juta rupiah bagi seluruh warga yang mendaftarkan nomor rekening melalui tautan pendaftaran tersebut sebelum akhir pekan ini.';
    document.getElementById('in-true').value = '0';
  } else {
    document.getElementById('in-title').value = 'Badan Pusat Statistik catat inflasi tahunan tetap terkendali';
    document.getElementById('in-text').value = 'Badan Pusat Statistik melaporkan tingkat inflasi tahunan pada bulan lalu tetap berada dalam kisaran sasaran pemerintah. Kelompok makanan, minuman, dan transportasi menjadi penyumbang utama pergerakan indeks harga konsumen secara nasional.';
    document.getElementById('in-true').value = '1';
  }
}

function clearForm() {
  document.getElementById('in-title').value = '';
  document.getElementById('in-text').value = '';
  document.getElementById('in-true').value = '';
}

async function doPredict() {
  const title = document.getElementById('in-title').value.trim();
  const text = document.getElementById('in-text').value.trim();
  if (!text) { alert('Masukkan teks berita terlebih dahulu.'); return; }
  const trueVal = document.getElementById('in-true').value;
  const btn = document.getElementById('btn-predict');
  btn.disabled = true; btn.textContent = 'Memproses...';

  try {
    const resp = await fetch('/api/predict', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        title, text,
        use_cleaning: document.getElementById('chk-clean').checked,
        explain: document.getElementById('chk-explain').checked,
        true_label: trueVal === '' ? null : parseInt(trueVal, 10)
      })
    });
    const d = await resp.json();
    if (!resp.ok) throw new Error(d.detail || 'Gagal memproses');

    document.getElementById('res-empty').classList.add('hidden');
    document.getElementById('res-box').classList.remove('hidden');

    const badge = document.getElementById('res-badge');
    badge.textContent = d.label_text === 'HOAKS' ? 'TERDETEKSI HOAKS' : 'BERITA VALID';
    badge.className = 'badge ' + (d.prediction === 0 ? 'hoaks' : 'valid');

    const matchEl = document.getElementById('res-match');
    if (d.true_label !== undefined) {
      matchEl.innerHTML = d.is_correct ? '<span class="ok">✔ Prediksi Sesuai Label</span>' : '<span class="err">✘ Prediksi Meleset</span>';
    } else {
      matchEl.textContent = '';
    }

    const ph = (d.prob_hoaks * 100).toFixed(2) + '%';
    const pv = (d.prob_valid * 100).toFixed(2) + '%';
    document.getElementById('p-hoaks-txt').textContent = ph;
    document.getElementById('p-valid-txt').textContent = pv;
    document.getElementById('p-hoaks-bar').style.width = ph;
    document.getElementById('p-valid-bar').style.width = pv;
    document.getElementById('m-conf').textContent = `${(d.confidence * 100).toFixed(2)}% (${d.confidence_level})`;
    document.getElementById('m-lat').textContent = `${d.latency_ms} ms`;
    document.getElementById('m-words').textContent = `${d.word_count} kata`;
    document.getElementById('res-clean').textContent = d.cleaned_text;

    const warnBox = document.getElementById('res-warnings');
    warnBox.innerHTML = (d.warnings || []).map(w => `<div class="warn">⚠ ${w}</div>`).join('');

    const tokWrap = document.getElementById('tok-wrap');
    if (d.top_tokens && d.top_tokens.length) {
      tokWrap.classList.remove('hidden');
      document.getElementById('res-tokens').innerHTML = d.top_tokens.map(t => `<span class="tok">${t.token} (${t.score})</span>`).join('');
    } else {
      tokWrap.classList.add('hidden');
    }

    historyRows.unshift({
      snippet: (title ? title + '. ' : '') + text,
      pred: d.label_text,
      ph,
      trueLabel: d.true_label,
      isCorrect: d.is_correct,
      lat: d.latency_ms + ' ms'
    });
    renderHistory();
  } catch (err) {
    alert('Error: ' + err.message);
  } finally {
    btn.disabled = false; btn.textContent = 'Deteksi Sekarang';
  }
}

function renderHistory() {
  const labeled = historyRows.filter(r => r.trueLabel !== undefined);
  const ok = labeled.filter(r => r.isCorrect).length;
  let statTxt = `Total diuji: ${historyRows.length}`;
  if (labeled.length) statTxt += ` | Berlabel: ${labeled.length} | Benar: ${ok}/${labeled.length} (${((ok/labeled.length)*100).toFixed(1)}%)`;
  document.getElementById('hist-stats').textContent = statTxt;

  document.getElementById('hist-body').innerHTML = historyRows.map((r, i) => `
    <tr>
      <td>${historyRows.length - i}</td>
      <td>${escapeHtml(r.snippet.slice(0, 110))}${r.snippet.length > 110 ? '...' : ''}</td>
      <td><b>${r.pred}</b></td>
      <td>${r.ph}</td>
      <td>${r.trueLabel === undefined ? '-' : (r.trueLabel === 0 ? 'HOAKS' : 'VALID')}</td>
      <td>${r.trueLabel === undefined ? '-' : (r.isCorrect ? '<span class="ok">Benar</span>' : '<span class="err">Salah</span>')}</td>
      <td>${r.lat}</td>
    </tr>
  `).join('');
}

function parseCsvLines(csvText) {
  const lines = [];
  let row = [], cur = '', inQ = false;
  for (let i = 0; i < csvText.length; i++) {
    const c = csvText[i], n = csvText[i+1];
    if (inQ) {
      if (c === '"' && n === '"') { cur += '"'; i++; }
      else if (c === '"') inQ = false;
      else cur += c;
    } else {
      if (c === '"') inQ = true;
      else if (c === ',') { row.push(cur); cur = ''; }
      else if (c === '\\n' || c === '\\r') {
        if (c === '\\r' && n === '\\n') i++;
        row.push(cur); cur = '';
        if (row.some(x => x.trim() !== '')) lines.push(row);
        row = [];
      } else cur += c;
    }
  }
  if (cur || row.length) { row.push(cur); lines.push(row); }
  return lines;
}

function loadCsvFile(input) {
  const file = input.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    const rows = parseCsvLines(reader.result);
    if (rows.length < 2) { alert('CSV kosong.'); return; }
    const header = rows[0].map(h => h.trim().toLowerCase());
    const tIdx = header.findIndex(h => ['text', 'teks', 'narasi', 'berita'].includes(h));
    const lIdx = header.findIndex(h => ['label', 'kelas'].includes(h));
    if (tIdx === -1) { alert('Kolom "text" tidak ditemukan pada header CSV.'); return; }
    const out = [];
    for (let i = 1; i < Math.min(rows.length, 201); i++) {
      const txt = (rows[i][tIdx] || '').replace(/[\\r\\n]+/g, ' ').trim();
      if (!txt) continue;
      if (lIdx !== -1 && rows[i][lIdx] !== undefined && rows[i][lIdx].trim() !== '') {
        out.push(`${rows[i][lIdx].trim()}|${txt}`);
      } else {
        out.push(txt);
      }
    }
    document.getElementById('batch-input').value = out.join('\\n');
  };
  reader.readAsText(file);
}

async function doBatch() {
  const raw = document.getElementById('batch-input').value.split(/\\r?\\n/).map(s => s.trim()).filter(Boolean);
  if (!raw.length) { alert('Masukkan minimal satu baris teks.'); return; }
  const items = raw.slice(0, 200).map(line => {
    const m = line.match(/^([01])\\s*\\|\\s*(.+)$/);
    if (m) return { true_label: parseInt(m[1], 10), text: m[2] };
    return { text: line, true_label: null };
  });

  const btn = document.getElementById('btn-batch');
  btn.disabled = true; btn.textContent = 'Memvalidasi...';
  try {
    const resp = await fetch('/api/predict-batch', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ items, use_cleaning: document.getElementById('chk-batch-clean').checked })
    });
    const d = await resp.json();
    if (!resp.ok) throw new Error(d.detail || 'Gagal memproses batch');

    const s = d.summary;
    const sumEl = document.getElementById('batch-summary');
    sumEl.classList.remove('hidden');
    let html = `<div class="stat">Total Teks<b>${s.total}</b></div>`;
    if (s.labeled > 0) {
      html += `
        <div class="stat">Akurasi<b>${(s.accuracy*100).toFixed(2)}%</b></div>
        <div class="stat">F1 Hoaks<b>${(s.f1_hoaks*100).toFixed(2)}%</b></div>
        <div class="stat">Benar<b>${s.correct} / ${s.labeled}</b></div>
        <div class="stat">TP / FP / FN / TN<b>${s.tp_hoaks} / ${s.fp} / ${s.fn} / ${s.tn_valid}</b></div>
      `;
    }
    sumEl.innerHTML = html;

    document.getElementById('batch-table').classList.remove('hidden');
    document.getElementById('batch-body').innerHTML = d.results.map(r => `
      <tr>
        <td>${r.no}</td>
        <td>${escapeHtml(r.snippet)}</td>
        <td><b>${r.label_text}</b></td>
        <td>${(r.prob_hoaks * 100).toFixed(2)}%</td>
        <td>${r.true_text || '-'}</td>
        <td>${r.true_text ? (r.is_correct ? '<span class="ok">Benar</span>' : '<span class="err">Salah</span>') : '-'}</td>
        <td>${r.latency_ms} ms</td>
      </tr>
    `).join('');
  } catch (err) {
    alert('Error: ' + err.message);
  } finally {
    btn.disabled = false; btn.textContent = 'Jalankan Validasi Massal';
  }
}

function escapeHtml(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE
