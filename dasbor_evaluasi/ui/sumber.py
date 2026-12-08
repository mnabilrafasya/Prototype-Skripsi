"""Pemuatan sumber (artefak, data uji, model, Grad-CAM) dengan cache dan pesan galat spesifik."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

import streamlit as st

from core.artifacts import Artefak, ArtefakGagal, muat_artefak
from core.hasil import BERKAS_HASIL_BATCH
from ui import tema

if TYPE_CHECKING:
    # pyrefly: ignore[missing-import]
    from torch import nn

    from core.data import DataUji
    from core.gradcam import GradCAM, HasilGradCAM
    from core.hasil import HasilBatch

AKAR = Path(__file__).resolve().parents[1]
DIR_ARTEFAK = AKAR / "artefak"
DIR_DATA_UJI = AKAR / "data_uji"
BERKAS_HASIL_TERSIMPAN = DIR_ARTEFAK / BERKAS_HASIL_BATCH

KUNCI_HASIL = "hasil_batch"
KUNCI_SUMBER_HASIL = "sumber_hasil"


def berhenti_dengan_galat(pesan: str) -> NoReturn:
    """Tampilkan galat, footer, lalu hentikan halaman."""
    st.error(pesan)
    tema.footer()
    st.stop()


@st.cache_resource(show_spinner="Memuat artefak")
def _artefak_tercache() -> Artefak:
    return muat_artefak(DIR_ARTEFAK)


@st.cache_resource(show_spinner="Memeriksa data uji")
def _data_uji_tercache() -> DataUji:
    from core.data import muat_data_uji

    return muat_data_uji(DIR_DATA_UJI, _artefak_tercache().manifest)


@st.cache_resource(show_spinner="Memuat model dan Grad-CAM")
def _model_dan_gradcam_tercache(metode: str) -> tuple[nn.Module, GradCAM]:
    from core.gradcam import GradCAM
    from core.model import muat_model

    artefak = _artefak_tercache()
    konfig = artefak.meta.best_configs[metode]
    model = muat_model(
        artefak.bobot[metode], float(konfig["dropout_rate"]), int(konfig["dense_units"])
    )
    return model, GradCAM(model)


def artefak() -> Artefak:
    """Artefak tervalidasi; bila gagal, tampilkan galat (nama berkas dan kolom) lalu berhenti."""
    try:
        return _artefak_tercache()
    except ArtefakGagal as e:
        berhenti_dengan_galat(str(e))


def data_uji() -> DataUji:
    """Data uji bawaan tervalidasi; galat menyebut jumlah citra yang ditemukan."""
    from core.data import DataUjiError

    artefak()
    try:
        return _data_uji_tercache()
    except DataUjiError as e:
        berhenti_dengan_galat(str(e))


def ambil_model(metode: str) -> nn.Module:
    """Model dari cache (st.cache_resource); dimuat sekali per metode."""
    from core.model import ModelError

    try:
        return _model_dan_gradcam_tercache(metode)[0]
    except ModelError as e:
        berhenti_dengan_galat(str(e))


def ambil_gradcam(metode: str) -> GradCAM:
    """Instance tunggal GradCAM dari cache (st.cache_resource) untuk metode terkait."""
    from core.model import ModelError

    try:
        return _model_dan_gradcam_tercache(metode)[1]
    except ModelError as e:
        berhenti_dengan_galat(str(e))


@st.cache_data(max_entries=12, show_spinner="Menghitung Grad-CAM ketiga model")
def hitung_gradcam_tiga_model(indeks_manifest: int) -> dict[str, HasilGradCAM]:
    """Hitung Grad-CAM ketiga model untuk satu citra pada indeks manifest (tercache)."""
    from core.data import baca_citra
    from core.gradcam import ALPHA_OVERLAY, hitung_gradcam_citra
    from core.konstanta import METODE

    du = data_uji()
    tf = transform()
    jalur = du.jalur([indeks_manifest])[0]
    tensor = tf(baca_citra(jalur, du.path[indeks_manifest]))
    return {
        m: hitung_gradcam_citra(ambil_gradcam(m), m, tensor, alpha=ALPHA_OVERLAY)
        for m in METODE
    }


def transform():
    """Praproses inferensi dari meta.json."""
    from core.data import buat_transform

    meta = artefak().meta
    return buat_transform(meta.img_size, meta.imagenet_mean, meta.imagenet_std)


def muat_hasil_penuh_tersimpan() -> HasilBatch | None:
    """Muat artefak/hasil_batch_penuh.csv (hasil run penuh aplikasi) ke session_state."""
    from core.hasil import HasilBatchError, muat_csv

    try:
        hasil = muat_csv(BERKAS_HASIL_TERSIMPAN, data_uji())
    except HasilBatchError as e:
        st.error(f"Gagal memuat hasil batch penuh tersimpan. {e}")
        return None
    st.session_state[KUNCI_HASIL] = hasil
    st.session_state[KUNCI_SUMBER_HASIL] = f"berkas {BERKAS_HASIL_BATCH}"
    return hasil


def hasil_tersimpan() -> HasilBatch | None:
    """Kembalikan hasil batch yang tersimpan di session_state, atau None bila belum ada."""
    return st.session_state.get(KUNCI_HASIL)


def keterangan_sumber(hasil: HasilBatch) -> str:
    """Keterangan ringkas asal hasil batch (detail perangkat tetap tersimpan di metadata CSV)."""
    asal = st.session_state.get(KUNCI_SUMBER_HASIL, "dijalankan pada sesi ini")
    tanggal = hasil.info.get("tanggal", "")[:10]
    if asal == "dijalankan pada sesi ini":
        return "Sumber hasil: inferensi langsung pada sesi ini (CPU)."
    return f"Sumber hasil: {asal} (dijalankan pada {tanggal}, CPU)."
