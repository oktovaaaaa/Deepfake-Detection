"""
Web cek hoaks: satu kotak teks, satu jawaban.

    python -m uvicorn app.web_deteksi_hoaks:app --port 8001

Model: training/hasil_training/v2/indobert_bilstm.pt (hasil training_v2.py).
Pakai model lain: HOAKS_CKPT=training/hasil_training/v2/indobert.pt
"""
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # lihat training_v2.py

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
# pembersihan dan arsitektur diambil dari skrip training, supaya teks yang masuk ke model sama persis
from gabung_dataset import is_indonesian
from gabung_dataset_v2 import MAKS_KATA, MIN_KATA, clean
from training_v2 import MODEL_NAME, TRANSFORMER

CKPT = Path(os.environ.get("HOAKS_CKPT", ROOT / "training" / "hasil_training" / "v2" / "indobert_bilstm.pt"))
# Di bawah skor ini tebakan model tidak lebih baik dari menebak acak (dicek di data test dan uji_klaim).
BATAS_YAKIN = 0.99
app_state = {}


@asynccontextmanager
async def lifespan(_):
    if not CKPT.exists():
        raise SystemExit(f"Model tidak ditemukan: {CKPT}\nLatih dulu dengan training_v2.py, atau salin berkasnya dari server.")
    perangkat = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hp = json.loads(CKPT.with_name(CKPT.stem + "_config.json").read_text(encoding="utf-8"))
    bobot = torch.load(CKPT, map_location="cpu", weights_only=True)
    nama = "IndoBERT + BiLSTM" if any(k.startswith("lstm.") for k in bobot) else "IndoBERT"
    model = TRANSFORMER[nama][1](hp)
    model.load_state_dict(bobot)
    app_state.update(model=model.to(perangkat).eval(), tok=AutoTokenizer.from_pretrained(MODEL_NAME),
                     perangkat=perangkat, max_len=hp["max_len"])
    print(f"Siap: {nama} di {perangkat}")
    yield


app = FastAPI(title="Cek Hoaks", lifespan=lifespan)


class Permintaan(BaseModel):
    text: str = Field(max_length=20_000)


@app.post("/api/predict")
def predict(p: Permintaan):
    kata = clean(p.text).split()
    if len(kata) < MIN_KATA:
        raise HTTPException(422, f"Teksnya terlalu pendek. Tempel minimal {MIN_KATA} kata.")
    teks = " ".join(kata[:MAKS_KATA])
    enc = app_state["tok"]([teks], truncation=True, max_length=app_state["max_len"], return_tensors="pt")
    with torch.inference_mode():
        logit = app_state["model"](**{k: v.to(app_state["perangkat"]) for k, v in enc.items()})
    hoaks, valid = torch.softmax(logit[0].float(), -1).tolist()  # label: 0 = hoaks, 1 = valid

    catatan = None
    if not is_indonesian(teks):
        catatan = "Model ini hanya dilatih dengan teks bahasa Indonesia."
    elif len(kata) > MAKS_KATA:
        catatan = f"Yang dibaca hanya {MAKS_KATA} kata pertama."
    return {"hasil": "belum pasti" if max(hoaks, valid) < BATAS_YAKIN else "hoaks" if hoaks > valid else "valid",
            "prob_hoaks": round(hoaks, 4), "prob_valid": round(valid, 4), "catatan": catatan}


@app.get("/")
def halaman():
    return FileResponse(Path(__file__).with_name("halaman.html"))
