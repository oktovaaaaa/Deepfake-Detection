"""
Dataset versi 2: perbaikan dari gabung_dataset.py. Dataset lama (merged/) tidak diubah.

Yang diperbaiki:
  1. Label TurnBackHoax dibaca dari tag judul, bukan dianggap hoaks semua. Tag ambigu dibuang.
  2. Teks "valid" Satria Data dibuang (labelnya terbukti campuran); tag TurnBackHoax yang dipakai.
  3. Nama media dihapus dengan batas kata, jadi "di antaranya" / "dalam tempo" tidak rusak.
  4. Artefak "scroll to continue", "advertisement", dan bagian "Penjelasan" pemeriksa fakta dibuang.
  5. Duplikat dicari berdasarkan kemiripan isi; teks yang mirip selalu berada di split yang sama.
  6. Panjang teks valid disamakan dengan sebaran panjang teks hoaks.
  7. Data uji klaim terpisah (uji_klaim.csv): klaim benar dan salah dari pemeriksa fakta yang sama.

Label: 1 = valid, 0 = hoaks
Output: "Dataset Certan Fake News/merged_v2"
  train.csv, val.csv, test.csv : text, label, source, grup
  uji_klaim.csv                : text, label, source (seimbang per situs, tidak ada di train/val/test)
  dataset_gabungan.csv         : semua data + text_penuh (sebelum dipotong) + split
  ringkasan.txt

Jalankan:  python training/gabung_dataset_v2.py
"""
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import CountVectorizer

import gabung_dataset as v1

ROOT, DL, SEED = v1.ROOT, v1.DL, v1.SEED
OUT = ROOT / "merged_v2"
BARU = ROOT / "downloads_baru" / "disarankan"
MIN_KATA, MAKS_KATA = 5, 120
MIRIP_GRUP, MIRIP_DUPLIKAT = 0.5, 0.8

# ---------------------------------------------------------------- label TurnBackHoax
TAG_JUDUL = re.compile(r"[\[\(]\s*([A-Za-z /+]+?)\s*[\]\)]")
TAG_HOAKS = {"SALAH", "HOAX", "HOAKS", "FALSE", "FITNAH", "DISINFORMASI", "MISINFORMASI", "PENIPUAN",
             "MODUS PENIPUAN", "INFORMASI PALSU", "HOAX+HASUT", "HOAX + HASUT"}
TAG_VALID = {"BENAR", "BERITA"}
AWAL_HOAKS = re.compile(r"^\W*(?:cek\s*fakta\W+)?(?:tidak\s+benar|hoaks?|hoax|salah|keliru|menyesatkan|sesat|"
                        r"disinformasi|misinformasi|fitnah|penipuan)\b(?!\s+satu)", re.I)
AWAL_VALID = re.compile(r"^\W*(?:cek\s*fakta\W+)?\(?benar\)?\s*[,:!]", re.I)


def label_tbh(judul):
    """1 = valid, 0 = hoaks, None = ambigu (KLARIFIKASI, EDUKASI, ISU, SATIR, tanpa penanda, ...)."""
    judul = str(judul)
    m = TAG_JUDUL.search(judul[:60])
    if m:
        tag = re.sub(r"\s+", " ", m.group(1)).upper()
        if tag in TAG_HOAKS:
            return 0
        if tag in TAG_VALID:
            return 1
    if AWAL_VALID.search(judul):
        return 1
    if not m and AWAL_HOAKS.search(judul):
        return 0
    return None


def load_tbh():
    a = pd.read_excel(DL / "indonesian-fact-and-hoax-political-news" / "Cleaned" / "dataset_turnbackhoax_10_cleaned.xlsx",
                      usecols=["Title", "Narasi"]).rename(columns={"Title": "judul", "Narasi": "narasi"})
    b = pd.read_csv(DL / "deteksi-berita-hoaks-indo-dataset" / "Cleaned Dataset V3" / "tbh_cleaned_v3.csv",
                    usecols=["judul", "narasi"])
    d = pd.concat([a.assign(source="linkgish_turnbackhoax"), b.assign(source="azis_turnbackhoax")])
    d["label"] = d["judul"].map(label_tbh)
    n_ambigu = int(d["label"].isna().sum())
    d = d.dropna(subset=["label"])
    return pd.DataFrame({"text": d["judul"].fillna("") + ". " + d["narasi"].fillna(""), "label": d["label"].astype(int),
                         "source": d["source"], "bertag": True}), n_ambigu


def muat_mentah():
    tbh, n_ambigu = load_tbh()
    satria = v1.load_satria_data()
    n_satria = int((satria["label"] == 1).sum())
    linkgish, azis = v1.load_linkgish(), v1.load_azis()
    bagian = [tbh, satria[satria["label"] == 0], v1.load_idnhoaxcorpus(), v1.load_irfanqs(), v1.load_political_local(),
              linkgish[linkgish["label"] == 1], azis[azis["label"] == 1], v1.load_komdigi()]
    df = pd.concat(bagian, ignore_index=True)
    df["bertag"] = df["bertag"].eq(True)
    return df, [f"TurnBackHoax ambigu (KLARIFIKASI, EDUKASI, tanpa penanda, dll.) dibuang: {n_ambigu}",
                f"Teks 'valid' Satria Data dibuang: {n_satria}"]


# ---------------------------------------------------------------- pembersihan
# Bentuk yang pasti nama media (tidak peka huruf besar/kecil)
MEDIA_PASTI = re.compile(
    r"\b(?:cnn\s*indonesia(?:\.com)?|kompas(?:\.com|\.id|\s*tv|iana)|tempo\.co|antara\s*news(?:\.com)?|"
    r"detik(?:\.com|com|news|health|finance|inet)|liputan\s*6(?:\.com)?|tribun(?:news)?(?:\.com)?|okezone(?:\.com)?|"
    r"kumparan|tirto(?:\.id)?|turn\s*back\s*hoa[xk]s?(?:\.id)?|mafindo|kominfo|komdigi|snopes(?:\.com)?)\b", re.I)
# Kata yang juga kata biasa: hanya dihapus bila ditulis sebagai nama media
MEDIA_NAMA = re.compile(r"\b(?:ANTARA|TEMPO|KOMPAS|DETIK|Kompas)\b|(?<=[a-z,] )Tempo\b(?! [Dd]ulu)|\(\s*Antara\s*\)")
URL = re.compile(r"https?://\S+|www\.\S+|\b[\w-]+\.(?:com|co|id|net|org)\b(?:/\S*)?", re.I)
ARTEFAK = re.compile(r"scroll\s+to\s+(?:continue|resume)\s*(?:with\s+)?content|continue\s+with\s+content|scroll\s+to|"
                     r"\badvertisement\b|gambas\s*:?\s*video\s*\w*", re.I)
# Mulai dari sini teks ditulis pemeriksa fakta, bukan isi klaim
PENJELASAN = re.compile(r"\b(?:penjelasan(?:\s+dan\s+fakta|\s*&\s*fakta)?\s*:|penjelasan\s+(?:akun|beredar|sebuah|fakta|telah)|"
                        r"hasil\s+(?:periksa|cek|penelusuran)\s+fakta|berdasarkan\s+hasil\s+penelusuran|setelah\s+(?:di)?telusuri)",
                        re.I)
LABEL_NARASI = re.compile(r"\b(?:sumber|narasi|kategori)\s*:\s*|\(?\barsip(?:\s+(?:cadangan|tautan))?\b\)?\s*:?", re.I)
AWALAN_CEK = re.compile(r"(^|\.\s+)\W*(?:cek\s*fakta\W+)?(?:tidak\s+benar|hoaks?|hoax|salah|keliru|menyesatkan|sesat|"
                        r"disinformasi|misinformasi|fitnah|penipuan|benar|klarifikasi)\b\s*[:,!)\-–]*\s*"
                        r"(?:ini\s+|dalam\s+|bahwa\s+|terkait\s+|resmi\s+|dari\s+)?", re.I)


def clean(t):
    t = TAG_JUDUL.sub(lambda m: " " if m.start() < 60 else m.group(0), str(t))
    m = PENJELASAN.search(t)
    if m:
        # teks penjelasan di awal dibuang penandanya saja, selain itu dipotong
        t = t[:m.start()] if len(t[:m.start()].split()) >= MIN_KATA else PENJELASAN.sub(" ", t)
    t = v1.BODY_DATELINE.sub(r"\1", t)
    t = AWALAN_CEK.sub(r"\1", t, count=1)
    t = ARTEFAK.sub(" ", t)
    t = MEDIA_PASTI.sub(" ", t)
    t = URL.sub(" ", t)
    t = MEDIA_NAMA.sub(" ", t)
    t = LABEL_NARASI.sub(" ", t)
    t = re.sub(r"[@#]\w+", " ", t)
    t = " ".join(s for s in re.split(r"(?<=[.!?\n])\s+", t) if not v1.FACTCHECK.search(s))
    t = re.sub(r"[^\w\s.,!?'\"%-]", " ", t.lower())
    t = re.sub(r"(?:^|(?<=\s))[-%'\"]+(?=\s|$)", " ", t)  # tanda baca yatim, mis. sisa "KOMPAS.com -"
    t = re.sub(r"\s+([.,!?])", r"\1", re.sub(r"\s+", " ", t))
    return re.sub(r"([.,!?])\1+", r"\1", t).strip(" .,-\"'")


def bersihkan(teks):
    with Pool() as p:
        return p.map(clean, teks, chunksize=500)


# ---------------------------------------------------------------- kemiripan isi
def pasangan_mirip(teks, n, ambang, maks_df=50):
    """Pasangan (i, j, skor) dengan skor = irisan n-gram kata / jumlah n-gram dokumen terpendek."""
    # n-gram yang muncul di lebih dari maks_df dokumen adalah kalimat baku, bukan tanda duplikat
    X = CountVectorizer(ngram_range=(n, n), token_pattern=r"[a-z0-9]+", binary=True, dtype=np.int32).fit_transform(teks)
    X = X[:, np.asarray(X.sum(0)).ravel() <= maks_df]
    ukuran = np.asarray(X.sum(1)).ravel()
    X = csr_matrix(X[:, np.asarray(X.sum(0)).ravel() >= 2])
    C = (X @ X.T).tocoo()
    a = C.row < C.col
    i, j, s = C.row[a], C.col[a], C.data[a]
    kecil, besar = np.minimum(ukuran[i], ukuran[j]), np.maximum(ukuran[i], ukuran[j])
    skor = s / np.where(kecil >= 5, kecil, besar)  # teks sangat pendek harus mirip di dua arah
    ok = (skor >= ambang) & (s >= 2)
    return i[ok], j[ok], skor[ok]


def semua_pasangan(teks):
    teks = pd.Series(teks).reset_index(drop=True)
    awal = teks.str.split().str[:15].str.join(" ")
    hasil = [pasangan_mirip(teks, 5, MIRIP_GRUP), pasangan_mirip(awal, 3, 0.6)]
    return tuple(np.concatenate(x) for x in zip(*hasil))


def komponen(i, j, n):
    return connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)), directed=False)[1]


def rapikan_duplikat(df, log):
    """Selesaikan konflik label, lalu sisakan satu wakil dari setiap kelompok teks yang hampir sama."""
    df = df.sort_values("bertag", ascending=False, kind="stable").reset_index(drop=True)
    i, j, skor = semua_pasangan(df["text_penuh"])
    df["grup"] = komponen(i, j, len(df))
    konflik = df.groupby("grup")["label"].transform("nunique") > 1
    tag = df[df["bertag"]].groupby("grup")["label"].agg(["nunique", "first"])
    acuan = df["grup"].map(tag.loc[tag["nunique"] == 1, "first"])
    buang = konflik & (df["label"] != acuan)  # tanpa acuan tag -> seluruh kelompok dibuang
    log.append(f"Dibuang karena label bertentangan dengan teks yang mirip: {int(buang.sum())}")

    hidup = (~buang).to_numpy(copy=True)
    tetangga = {}
    for a, b in zip(i[skor >= MIRIP_DUPLIKAT], j[skor >= MIRIP_DUPLIKAT]):
        tetangga.setdefault(max(a, b), []).append(min(a, b))
    for b in sorted(tetangga):  # urutan: data bertag didahulukan
        if hidup[b] and any(hidup[a] for a in tetangga[b]):
            hidup[b] = False
    log.append(f"Dibuang karena duplikat / hampir duplikat: {int((~buang).sum() - hidup.sum())}")
    return df[hidup].reset_index(drop=True)


# ---------------------------------------------------------------- data uji klaim
ISYARAT = re.compile(r"klarifikasi|bantah|benarkah|hoaks|hoax|fakta|tidak benar|penjelasan", re.I)


def muat_klaim():
    x = pd.concat([pd.read_csv(BARU / "x-fact" / f"{f}.tsv", sep="\t", quoting=3)
                   for f in ("train.all", "dev.all", "test.all", "ood")])
    x = x[(x["language"] == "id") & x["label"].isin(["true", "false"])]
    x = pd.DataFrame({"text": x["claim"], "label": (x["label"] == "true").astype(int), "source": x["site"]})
    j = pd.read_csv(BARU / "jibranfawaid_turnbackhoax" / "Scrapping.csv", sep=";", encoding="latin-1", engine="python",
                    on_bad_lines="skip").dropna(subset=["Headline"])
    j = pd.DataFrame({"text": j["Headline"], "label": j["Label"].astype(int), "source": "turnbackhoax.id"})
    c = pd.read_csv(BARU / "google_claimreview_id" / "claimreview_indonesia.csv").fillna("")
    r = c["rating"].str.lower().str.strip()
    c = c.assign(label=np.select([r.str.match(r"benar\b"), r.str.match(r"(?:keliru|salah|hoaks)\b")], [1, 0], -1))
    c = c[c["label"] >= 0]
    c = pd.DataFrame({"text": c["claim"], "label": c["label"],
                      "source": np.where(c["domain"].str.contains("tempo"), "cekfakta.tempo.co", "situs_lain")})
    k = pd.concat([x, j, c], ignore_index=True)
    return k[~k["text"].astype(str).str.contains(ISYARAT)].reset_index(drop=True)


def buat_uji_klaim(df, log):
    """Ambil klaim benar + klaim salah dengan jumlah sama per situs, lalu keluarkan kembarannya dari df."""
    k = muat_klaim()
    k["text_penuh"] = bersihkan(k["text"])
    k = k[k["text_penuh"].str.split().str.len() >= MIN_KATA].reset_index(drop=True)
    i, j, _ = semua_pasangan(k["text_penuh"])
    k["g"] = komponen(i, j, len(k))
    k = k[k.groupby("g")["label"].transform("nunique") == 1].drop_duplicates("g")
    pilih = []
    for _, s in k.groupby("source"):
        n = int(min((s["label"] == 1).sum(), (s["label"] == 0).sum()))
        pilih += [s[s["label"] == l].sample(n, random_state=SEED) for l in (0, 1)]
    k = pd.concat(pilih).sample(frac=1, random_state=SEED).reset_index(drop=True)

    i, j, _ = semua_pasangan(pd.concat([k["text_penuh"], df["text_penuh"]]))
    n = len(k)
    kena = set(df["grup"].iloc[np.unique(np.concatenate([j[(i < n) & (j >= n)], i[(j < n) & (i >= n)]])) - n])
    sisa = df[~df["grup"].isin(kena)].reset_index(drop=True)
    log.append(f"Dikeluarkan dari train/val/test karena mirip data uji klaim: {len(df) - len(sisa)}")
    return sisa, pd.DataFrame({"text": k["text_penuh"], "label": k["label"], "source": k["source"]})


# ---------------------------------------------------------------- panjang teks & split
def samakan_panjang(df):
    """Teks valid dipotong mengikuti sebaran panjang teks hoaks, supaya panjang tidak membocorkan label."""
    rng = np.random.default_rng(SEED)
    kata = df["text_penuh"].str.split()
    panjang = kata.str.len().clip(upper=MAKS_KATA).to_numpy()
    hoaks = (df["label"] == 0).to_numpy()
    target = panjang.copy()
    target[~hoaks] = np.minimum(panjang[~hoaks], rng.choice(panjang[hoaks], size=(~hoaks).sum()))
    return [" ".join(k[:t]).strip(" .,!?-\"'") for k, t in zip(kata, target)]


def bagi(df):
    """80/10/10 terstratifikasi (label x sumber) pada tingkat grup, bukan baris."""
    g = df.groupby("grup").agg(label=("label", "first"), source=("source", "first")).sample(frac=1, random_state=SEED)
    s = g.groupby(["label", "source"])
    r = (s.cumcount() + 0.5) / s["label"].transform("size")
    return df["grup"].map(pd.Series(np.select([r < .8, r < .9], ["train", "val"], "test"), index=g.index))


# ---------------------------------------------------------------- main
def bangun(df, log):
    log.insert(0, f"Data mentah terpakai: {len(df)}")
    df["text_penuh"] = bersihkan(df["text"].fillna(""))
    n = len(df)
    df = df[df["text_penuh"].str.split().str.len() >= MIN_KATA]
    log.append(f"Dibuang teks < {MIN_KATA} kata: {n - len(df)}")
    n = len(df)
    df = df[df["text_penuh"].map(v1.is_indonesian)]
    log.append(f"Dibuang teks bukan bahasa Indonesia: {n - len(df)}")
    df = rapikan_duplikat(df, log)
    df, uji = buat_uji_klaim(df, log)
    # Putaran kedua: setelah duplikat hilang, kalimat baku berkurang dan pasangan baru bisa terlihat
    df = rapikan_duplikat(df, log)
    df["text"] = samakan_panjang(df)
    df["split"] = bagi(df)
    return df.sample(frac=1, random_state=SEED).reset_index(drop=True), uji


def main():
    df, log = muat_mentah()
    df, uji = bangun(df, log)
    OUT.mkdir(exist_ok=True)
    for s in ("train", "val", "test"):
        df.loc[df["split"] == s, ["text", "label", "source", "grup"]].to_csv(OUT / f"{s}.csv", index=False)
    uji.to_csv(OUT / "uji_klaim.csv", index=False)
    df[["text", "text_penuh", "label", "source", "grup", "split"]].to_csv(OUT / "dataset_gabungan.csv", index=False)

    log.append(f"\nTOTAL BERSIH: {len(df)}  (valid=1: {(df.label == 1).sum()}, hoaks=0: {(df.label == 0).sum()})")
    log.append("Per split:\n" + pd.crosstab(df["split"], df["label"]).to_string())
    log.append("\nPer sumber:\n" + pd.crosstab(df["source"], df["label"]).to_string())
    log.append(f"\nUJI KLAIM: {len(uji)}\n" + pd.crosstab(uji["source"], uji["label"]).to_string())
    (OUT / "ringkasan.txt").write_text("\n".join(log), encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
