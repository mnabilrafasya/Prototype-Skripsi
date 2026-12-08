"""Tes halaman Streamlit Tahap 4 (halaman 4 dan 5) dengan AppTest."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from core.artifacts import Artefak
from core.data import indeks_contoh_laporan
from core.formatting import format_angka
from core.hasil import HasilBatch, WaktuModel, kumpulkan_info
from core.konstanta import METODE
from ui import sumber

AKAR = Path(__file__).resolve().parents[1]


def _buat_hasil_uji(artefak: Artefak, indeks: np.ndarray) -> HasilBatch:
    m = artefak.manifest
    rng = np.random.default_rng(42)
    return HasilBatch(
        indeks=indeks,
        metode=METODE,
        prediksi={k: m[f"pred_{k}"].to_numpy()[indeks].astype(np.int64) for k in METODE},
        proba_prediksi={k: rng.uniform(0.6, 0.99, len(indeks)).astype(np.float64) for k in METODE},
        waktu={k: WaktuModel(len(indeks), 10.0, 9.0) for k in METODE},
        info=kumpulkan_info(16, "semua data uji"),
    )


def test_halaman_5_tidak_mengimpor_pustaka_pelatihan_atau_uji_statistik() -> None:
    jalur = AKAR / "pages" / "5_Riwayat_dan_MultiSeed.py"
    pohon = ast.parse(jalur.read_text(encoding="utf-8"), filename=str(jalur))
    terlarang = {"torch", "torchvision", "scipy", "statsmodels", "sklearn"}
    for simpul in ast.walk(pohon):
        if isinstance(simpul, ast.Import):
            for n in simpul.names:
                assert n.name.split(".")[0] not in terlarang
        elif isinstance(simpul, ast.ImportFrom) and simpul.module:
            assert simpul.module.split(".")[0] not in terlarang


def test_halaman_5_menampilkan_riwayat_dan_multiseed_dari_artefak() -> None:
    at = AppTest.from_file(str(AKAR / "pages" / "5_Riwayat_dan_MultiSeed.py"), default_timeout=30)
    at.run()
    assert not at.exception
    assert at.title[0].value == "Riwayat Pencarian dan Multi-Seed"
    assert any("tidak dihitung ulang di aplikasi" in i.value for i in at.info)
    # 3 expander tertutup bawaan: riwayat trial, Efisiensi Pencarian, per seed
    assert len(at.expander) == 3
    assert all(not e.proto.expanded for e in at.expander)
    assert "Efisiensi Pencarian" in [e.proto.label for e in at.expander]
    df_waktu = next(
        d.value for d in at.dataframe if "Rata-rata kolom training_time_sec (detik)" in d.value.columns
    )
    assert "Waktu rata-rata per trial — total/jumlah trial (detik)" in df_waktu.columns
    df_ef = next(
        d.value for d in at.dataframe if "Median val F1" in d.value.columns and "Seed pencarian" not in d.value.columns
    )
    assert len(df_ef) == 3
    assert "Trial >= 0,95" in df_ef.columns
    assert "% trial >= 0,95" in df_ef.columns
    assert "% trial < 0,85" in df_ef.columns
    # Berkas seed7 dan seed99 ada di artefak/: tabel lintas seed dan keterangan deskriptif harus tampil
    df_seed = next(
        d.value for d in at.dataframe if "Seed pencarian" in d.value.columns
    )
    assert len(df_seed) == 6
    assert any("deskriptif, bukan uji signifikansi" in c.value for c in at.caption)
    df_ms = next(
        d.value for d in at.dataframe if "Simpangan baku F1-score macro (ddof = 1)" in d.value.columns
    )
    assert len(df_ms) == 3
    df_wil = next(
        d.value for d in at.dataframe if "A menang / B menang / seri" in d.value.columns
    )
    assert len(df_wil) == 3


def test_halaman_4_tombol_8_contoh_dan_daftar_salah_klasifikasi(artefak: Artefak) -> None:
    at = AppTest.from_file(str(AKAR / "pages" / "4_Analisis_Kesalahan.py"), default_timeout=120)
    at.session_state[sumber.KUNCI_HASIL] = _buat_hasil_uji(artefak, np.arange(1600))
    at.session_state[sumber.KUNCI_SUMBER_HASIL] = "dijalankan pada sesi ini"
    at.run()
    assert not at.exception
    assert at.title[0].value == "Analisis Kesalahan dan Grad-CAM"
    assert len(at.tabs) == 2
    # Hanya 1 tabel ringkas daftar salah klasifikasi (tabel info duplikat dihapus)
    assert len(at.dataframe) == 1
    assert list(at.dataframe[0].value.columns) == [
        "Indeks manifest",
        "Berkas",
        "Label asli",
        "Grid Search",
        "Random Search",
        "Optuna (TPE)",
    ]

    # Klik tombol "Muat 8 contoh laporan" dan pastikan urutannya persis sama dengan notebook
    at.button(key="tombol_muat_8_contoh").click().run()
    assert not at.exception
    assert len(at.dataframe) == 2
    df_8 = next(d.value for d in at.dataframe if "Urutan" in d.value.columns)
    harapan_indeks = [format_angka(int(i)) for i in indeks_contoh_laporan()]
    assert df_8["Indeks manifest"].tolist() == harapan_indeks
    assert df_8["Indeks manifest"].tolist() != sorted(harapan_indeks)

    # Ganti pilihan dropdown contoh laporan harus berjalan lancar tanpa error
    at.selectbox(key="pilih_contoh_8").select_index(1).run()
    assert not at.exception


def test_halaman_4_cache_gradcam_dan_tanpa_matplotlib(monkeypatch: pytest.MonkeyPatch) -> None:
    import core.gradcam as mod_gradcam

    sumber.hitung_gradcam_tiga_model.clear()
    panggilan: list[str] = []
    asli = mod_gradcam.hitung_gradcam_citra

    def spion(gradcam, metode, img_tensor, alpha=mod_gradcam.ALPHA_OVERLAY):
        panggilan.append(metode)
        return asli(gradcam, metode, img_tensor, alpha=alpha)

    monkeypatch.setattr(mod_gradcam, "hitung_gradcam_citra", spion)
    pertama = sumber.hitung_gradcam_tiga_model(137)
    kedua = sumber.hitung_gradcam_tiga_model(137)
    assert len(panggilan) == 3
    assert set(pertama) == set(METODE) and set(kedua) == set(METODE)

    skrip = """
import sys
from streamlit.testing.v1 import AppTest
at = AppTest.from_file("pages/4_Analisis_Kesalahan.py", default_timeout=120).run()
assert not at.exception
at.button(key="tombol_muat_8_contoh").click().run()
assert not at.exception
at.selectbox(key="pilih_contoh_8").select_index(1).run()
assert not at.exception
assert "matplotlib" not in sys.modules, "matplotlib tidak boleh dimuat sebelum unduh PNG diklik"
"""
    hasil = subprocess.run(
        [sys.executable, "-c", skrip],
        cwd=str(AKAR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert hasil.returncode == 0, f"{hasil.stdout}\n{hasil.stderr}"
