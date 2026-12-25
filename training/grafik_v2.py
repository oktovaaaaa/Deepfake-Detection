"""
Membuat semua grafik dari hasil training_v2.py, tanpa melatih ulang.

    python training/grafik_v2.py                      # membaca training/hasil_training/v2/
    python training/grafik_v2.py --hasil folder_lain

Hasil: <folder hasil>/grafik/*.png. Dipanggil otomatis di akhir training_v2.py. Grafik yang datanya
belum ada dilewati.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

BASE = Path(__file__).resolve().parent
TINTA, TINTA2, GRID, SUMBU, ABU, BIRU = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#8a8a8a", "#257de0"
# warna + bentuk penanda tetap untuk tiap model di semua grafik (aman untuk buta warna & cetak hitam putih)
GAYA = {"TF-IDF + SVM": ("#f47230", "s"), "IndoBERT": (BIRU, "o"), "IndoBERT + BiLSTM": ("#00b894", "D")}
NAMA_DATA = {"test": "Test biasa", "uji_klaim": "Uji klaim"}
BIRU_BERTAHAP = LinearSegmentedColormap.from_list("biru", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0f4a96"])

plt.rcParams.update({
    "font.size": 9, "text.color": TINTA, "axes.labelcolor": TINTA2, "xtick.color": TINTA2, "ytick.color": TINTA2,
    "axes.edgecolor": SUMBU, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8, "xtick.major.size": 0,
    "ytick.major.size": 0, "axes.titlesize": 10, "axes.titlelocation": "left", "axes.titleweight": "bold",
    "legend.frameon": False, "lines.linewidth": 2, "lines.solid_capstyle": "round", "savefig.dpi": 200,
})


def angka(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def sumbu_koma(sumbu):
    sumbu.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",") if abs(x) > 1e-9 else "0"))


def simpan(fig, folder, nama, judul, catatan, legenda=None):
    """Judul (dan legenda bersama, bila ada) di atas, catatan cara membaca di bawah."""
    t = fig.get_figheight()
    fig.tight_layout(rect=(0, 0.17 * (catatan.count("\n") + 1.6) / t, 1, 1 - (0.62 if legenda else 0.36) / t))
    if legenda:
        fig.legend(*legenda, loc="upper left", ncols=len(legenda[0]), bbox_to_anchor=(0.005, 1 - 0.33 / t), borderaxespad=0)
    fig.text(0.012, 1 - 0.1 / t, judul, fontsize=12, fontweight="bold", va="top")
    fig.text(0.012, 0.09 / t, catatan, fontsize=8, color=TINTA2, va="bottom", linespacing=1.35)
    fig.savefig(folder / nama, facecolor="white")
    plt.close(fig)
    print("  grafik:", nama)


def muat_run(hasil):
    """Daftar run pada dataset yang terakhir dipakai (sisa run dari dataset lama diabaikan)."""
    berkas = sorted((hasil / "run").glob("*.json"))
    if not berkas:
        raise SystemExit(f"Belum ada hasil training di {hasil}")
    isi = {p: json.loads(p.read_text(encoding="utf-8")) for p in berkas}
    data = isi[max(berkas, key=lambda p: p.stat().st_mtime)]["cfg"]["data"]
    return [{"nama": p.stem.split("__")[0], "stem": p.stem, "model": d["cfg"]["model"], "seed": d["cfg"]["seed"],
             "riwayat": pd.DataFrame(d["info"].get("riwayat", []))} for p, d in isi.items() if d["cfg"]["data"] == data]


def prediksi_e1(hasil, run, model, data):
    return [pd.read_csv(hasil / "prediksi" / f"{r['stem']}__{data}.csv") for r in run
            if r["nama"] == "e1" and r["model"] == model]


# ---------------------------------------------------------------- grafik
def kurva_training(hasil, folder, run):
    per_model = {m: [r for r in run if r["nama"] == "e1" and r["model"] == m and len(r["riwayat"])] for m in GAYA}
    per_model = {m: r for m, r in per_model.items() if r}
    if not per_model:
        return "belum ada IndoBERT yang dilatih"
    fig, ax = plt.subplots(2, len(per_model), figsize=(4.4 * len(per_model) + 0.4, 6), squeeze=False, sharex=True, sharey="row")
    tanpa_loss = 0
    for k, (m, daftar) in enumerate(per_model.items()):
        for i, r in enumerate(daftar):
            h = r["riwayat"]
            terbaik = h.loc[h.val_macro_f1.idxmax()]
            ax[0, k].plot(h.epoch, h.loss, color=ABU, marker="o", ms=4, lw=1.6, label="Loss latih" if i == 0 else None)
            if "val_loss" in h:
                ax[0, k].plot(h.epoch, h.val_loss, color=BIRU, marker="o", ms=4, lw=1.6, label="Loss validasi" if i == 0 else None)
                ax[0, k].plot(terbaik.epoch, terbaik.val_loss, "o", ms=9, color=BIRU, mec="white", mew=1.5, zorder=4)
            else:
                tanpa_loss += 1
            ax[1, k].plot(h.epoch, h.val_macro_f1, color=BIRU, marker="o", ms=4, lw=1.6)
            ax[1, k].plot(terbaik.epoch, terbaik.val_macro_f1, "o", ms=9, color=BIRU, mec="white", mew=1.5, zorder=4,
                          label="Epoch terpilih" if i == 0 else None)
        ax[0, k].set_title(m)
        ax[1, k].set_xlabel("Epoch")
    epoch = max(r["riwayat"].epoch.max() for daftar in per_model.values() for r in daftar)
    ax[0, 0].set_ylim(0, 1.05 * ax[0, 0].get_ylim()[1])  # setelah semua model digambar, supaya tidak ada yang terpotong
    ax[1, 0].set_xticks(range(1, epoch + 1))
    ax[1, 0].set_xlim(0.7, epoch + 0.3)
    ax[0, 0].set_ylabel("Loss")
    ax[1, 0].set_ylabel("Macro-F1 validasi")
    for baris in ax[:, 0]:
        baris.legend(loc="best")
        sumbu_koma(baris.yaxis)
    simpan(fig, folder, "1_kurva_training.png", "Kurva training",
           "Satu garis = satu seed. Titik besar = epoch terpilih (macro-F1 validasi tertinggi).\n"
           "Loss latih turun sementara loss validasi naik = tanda overfitting.")
    if tanpa_loss:
        return f"{tanpa_loss} run dilatih dengan skrip versi lama, jadi loss validasinya tidak tergambar"


def tuning_lr(hasil, folder, run):
    if not (hasil / "tuning_lr.csv").exists():
        return "tuning belum dijalankan"
    d = pd.read_csv(hasil / "tuning_lr.csv")
    lr = sorted(d.lr_bert.unique())
    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    model = [m for m in GAYA if m in set(d.model)]
    for i, m in enumerate(model):
        q = d[d.model == m].sort_values("lr_bert")
        x = np.array([lr.index(v) for v in q.lr_bert]) + (i - (len(model) - 1) / 2) * 0.16
        warna, bentuk = GAYA[m]
        ax.errorbar(x, q.val_macro_f1, yerr=[q.val_macro_f1 - q.ci_bawah, q.ci_atas - q.val_macro_f1], color=warna, marker=bentuk,
                    ms=9, mec="white", mew=1.2, ls="none", elinewidth=1.4, label=m)
        kiri = i == 0 and len(model) > 1  # label di sisi luar supaya tidak menimpa model sebelahnya
        for xx, r in zip(x, q.itertuples()):
            if r.terpilih == "ya":
                ax.annotate(f"terpilih\n{angka(r.val_macro_f1)}", (xx, r.val_macro_f1), xytext=(-9 if kiri else 9, 0),
                            textcoords="offset points", ha="right" if kiri else "left", va="center", fontsize=8)
    ax.set_xticks(range(len(lr)), [f"{v:g}".replace("e-0", "e-") for v in lr])
    ax.set_xlim(-0.4, len(lr) - 0.6)
    ax.margins(y=0.15)
    ax.set_xlabel("Learning rate BERT")
    ax.set_ylabel("Macro-F1 validasi")
    ax.grid(axis="x", visible=False)
    sumbu_koma(ax.yaxis)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncols=2)
    simpan(fig, folder, "2_tuning_learning_rate.png", "Hasil tuning learning rate",
           "Garis tegak = selang kepercayaan 95% (bootstrap data validasi).\n"
           "Kalau selangnya banyak tumpang tindih, jangan mengklaim satu learning rate terbukti lebih baik.")


def perbandingan_model(hasil, folder, run):
    if not (hasil / "ringkasan_e1.csv").exists():
        return "E1 belum dijalankan"
    d = pd.read_csv(hasil / "ringkasan_e1.csv")
    model = list(dict.fromkeys(d.model))
    fig, ax = plt.subplots(figsize=(8, 0.62 * len(model) + 1.9))
    for y, m in enumerate(model):
        q = d[d.model == m].set_index("data")
        ax.plot(q.macro_f1, [y] * len(q), color=GRID, lw=5, zorder=1)
        for data, warna, geser in (("test", ABU, 9), ("uji_klaim", BIRU, -15)):
            r = q.loc[data]
            if pd.notna(r.macro_f1_ci_bawah):
                ax.plot([r.macro_f1_ci_bawah, r.macro_f1_ci_atas], [y, y], color=warna, lw=1.4, zorder=2)
            ax.plot(r.macro_f1, y, "o", ms=9, color=warna, mec="white", mew=1.5, zorder=3, label=NAMA_DATA[data] if y == 0 else None)
            teks = angka(r.macro_f1) + (f" ± {angka(r.macro_f1_sd)}" if pd.notna(r.macro_f1_sd) else "")
            ax.annotate(teks, (r.macro_f1, y), xytext=(0, geser), textcoords="offset points", ha="center", fontsize=8)
    ax.set_yticks(range(len(model)), model, color=TINTA)
    ax.set_ylim(len(model) - 0.45, -0.6)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Macro-F1")
    ax.grid(axis="y", visible=False)
    sumbu_koma(ax.xaxis)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    simpan(fig, folder, "3_test_vs_uji_klaim.png", "Macro-F1 di test biasa dan di uji klaim",
           "Garis tipis = selang kepercayaan 95% (bootstrap). ± = simpangan baku antar-seed.\n"
           "Di uji klaim, label tidak bisa ditebak dari sumbernya.")


def confusion(hasil, folder, run):
    model = [m for m in ("TF-IDF + LogReg", *GAYA) if prediksi_e1(hasil, run, m, "test")]
    if not model:
        return "E1 belum dijalankan"
    fig, ax = plt.subplots(2, len(model), figsize=(2.45 * len(model) + 0.8, 6.3), squeeze=False)
    for i, data in enumerate(NAMA_DATA):
        for k, m in enumerate(model):
            cm = np.mean([[[((p.label == a) & (p.prediksi == b)).sum() for b in (0, 1)] for a in (0, 1)]
                          for p in prediksi_e1(hasil, run, m, data)], axis=0)
            persen, a = cm / cm.sum(1, keepdims=True), ax[i, k]
            a.imshow(persen, cmap=BIRU_BERTAHAP, vmin=0, vmax=1)
            for r in (0, 1):
                for c in (0, 1):
                    warna = "white" if persen[r, c] > 0.6 else TINTA
                    a.text(c, r - 0.08, f"{angka(100 * persen[r, c], 1)}%", ha="center", va="center", color=warna, fontsize=11)
                    a.text(c, r + 0.2, f"{cm[r, c]:,.0f}".replace(",", "."), ha="center", va="center", color=warna, fontsize=8)
            a.set_xticks((0, 1), ("Hoaks", "Valid") if i == 1 else ("", ""))
            a.set_yticks((0, 1), ("Hoaks", "Valid") if k == 0 else ("", ""))
            a.set_xticks((0.5,), minor=True)
            a.set_yticks((0.5,), minor=True)
            a.grid(False)
            a.grid(True, which="minor", color="white", lw=2)
            a.tick_params(which="minor", length=0)
            a.set_axisbelow(False)
            for s in a.spines.values():
                s.set_visible(False)
            if i == 0:
                a.set_title(m, fontsize=9.5)
            a.set_xlabel("Prediksi" if i == 1 else " ")
        ax[i, 0].set_ylabel(f"{NAMA_DATA[data]}\nLabel asli", color=TINTA)
    simpan(fig, folder, "4_confusion_matrix.png", "Confusion matrix",
           "Persentase dihitung per baris label asli. Angka kecil = jumlah teks (rata-rata antar-seed).")


def roc_pr(hasil, folder, run):
    model = [m for m in GAYA if prediksi_e1(hasil, run, m, "test")]
    if not model:
        return "E1 belum dijalankan"
    fig, ax = plt.subplots(2, 2, figsize=(8.8, 8.4))
    for i, data in enumerate(NAMA_DATA):
        for m in model:
            warna, auc, ap = GAYA[m][0], [], []
            garis = []
            for p in prediksi_e1(hasil, run, m, data):
                hoaks, skor = 1 - p.label, -p.skor
                fpr, tpr, _ = roc_curve(hoaks, skor)
                pre, rec, _ = precision_recall_curve(hoaks, skor)
                garis += [ax[i, 0].plot(fpr, tpr, color=warna, lw=1.6)[0],
                          ax[i, 1].plot(rec[:-1], pre[:-1], color=warna, lw=1.6)[0]]
                auc.append(roc_auc_score(hoaks, skor))
                ap.append(average_precision_score(hoaks, skor))
            garis[0].set_label(f"{m} (AUC {angka(np.mean(auc))})")
            garis[1].set_label(f"{m} (AP {angka(np.mean(ap))})")
        acak = {"color": TINTA2, "lw": 1.3, "ls": (0, (5, 3)), "zorder": 1}
        ax[i, 0].plot([0, 1], [0, 1], label="Tebakan acak (AUC 0,500)", **acak)
        ax[i, 1].plot([0, 1], [hoaks.mean()] * 2, label=f"Tebakan acak (AP {angka(hoaks.mean())})", **acak)
        ax[i, 0].set(title=f"{NAMA_DATA[data]}: ROC", xlabel="Teks valid yang dikira hoaks (FPR)", ylabel="Hoaks yang tertangkap (recall)")
        ax[i, 1].set(title=f"{NAMA_DATA[data]}: Precision-Recall", xlabel="Hoaks yang tertangkap (recall)", ylabel="Precision hoaks")
        ax[i, 0].legend(loc="lower right", fontsize=8)
        ax[i, 1].legend(loc="lower left", fontsize=8)
        for a in ax[i]:
            a.set(xlim=(-0.01, 1.01), ylim=(0, 1.02))
            sumbu_koma(a.xaxis)
            sumbu_koma(a.yaxis)
    simpan(fig, folder, "5_roc_dan_precision_recall.png", "Kurva ROC dan Precision-Recall (kelas hoaks)",
           "Satu garis = satu seed; angka AUC dan AP adalah rata-rata antar-seed.")


def lintas_sumber(hasil, folder, run):
    if not (hasil / "ringkasan_e2.csv").exists():
        return "E2 belum dijalankan"
    d = pd.read_csv(hasil / "ringkasan_e2.csv")
    sumber, model = list(dict.fromkeys(d.sumber_uji)), [m for m in GAYA if m in set(d.model)]
    fig, ax = plt.subplots(1, 2, figsize=(9, 0.95 * len(sumber) + 1.9), sharey=True)
    for a, metrik, nama in ((ax[0], "macro_f1", "Macro-F1"), (ax[1], "recall_valid", "Recall valid")):
        for y, s in enumerate(sumber):
            q = d[d.sumber_uji == s].set_index("model")
            if metrik == "macro_f1":
                v = q.loc["Selalu tebak mayoritas", metrik]
                a.plot([v, v], [y - 0.36, y + 0.36], color=TINTA2, lw=1.5, ls=(0, (4, 2)), zorder=1,
                       label="Selalu tebak mayoritas" if y == 0 else None)
            for i, m in enumerate(model):
                yy, (warna, bentuk) = y + (i - (len(model) - 1) / 2) * 0.27, GAYA[m]
                v, sd = q.loc[m, metrik], q.loc[m, f"{metrik}_sd"]
                if pd.notna(sd):
                    a.plot([max(v - sd, 0), min(v + sd, 1)], [yy, yy], color=warna, lw=1.4, zorder=2)
                a.plot(v, yy, bentuk, ms=8, color=warna, mec="white", mew=1.2, zorder=3, label=m if y == 0 else None)
                kanan = min(v + (sd if pd.notna(sd) else 0), 1)
                a.annotate(angka(v, 2), (kanan, yy), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8)
        a.set_title(nama)
        a.set_xlim(0, 1.12)
        a.set_xticks(np.arange(0, 1.01, 0.2))
        a.grid(axis="y", visible=False)
        sumbu_koma(a.xaxis)
    jumlah = d.drop_duplicates("sumber_uji").set_index("sumber_uji").jumlah_uji
    ax[0].set_yticks(range(len(sumber)), [f"{s}\n(n = {jumlah[s]:,})".replace(",", ".") for s in sumber], color=TINTA)
    ax[0].set_ylim(len(sumber) - 0.5, -0.5)
    simpan(fig, folder, "6_lintas_sumber.png", "Uji lintas sumber (E2)",
           "Setiap sumber diuji dengan model yang tidak pernah melihat sumber itu. Garis tipis = ± simpangan baku antar-seed.",
           legenda=ax[0].get_legend_handles_labels())


GRAFIK = [kurva_training, tuning_lr, perbandingan_model, confusion, roc_pr, lintas_sumber]


def buat_semua(hasil):
    hasil = Path(hasil)
    run, folder = muat_run(hasil), hasil / "grafik"
    folder.mkdir(exist_ok=True)
    print(f"\n--- grafik -> {folder} ---")
    for f in GRAFIK:
        try:
            pesan = f(hasil, folder, run)
        except Exception as e:  # satu grafik gagal tidak menghentikan grafik lain
            pesan = f"GAGAL ({type(e).__name__}: {e})"
            plt.close("all")
        if pesan:
            print(f"  [CATATAN] {f.__name__}: {pesan}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Grafik hasil training_v2.py")
    ap.add_argument("--hasil", type=Path, default=BASE / "hasil_training" / "v2")
    buat_semua(ap.parse_args().hasil)
