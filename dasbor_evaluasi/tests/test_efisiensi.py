"""Tes perhitungan efisiensi pencarian (core.efisiensi) dan grafik distribusinya."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from core.artifacts import Artefak
from core.efisiensi import ringkasan_efisiensi_trial, ringkasan_seed_pencarian
from core.konstanta import (
    AMBANG_F1_BAGUS,
    AMBANG_F1_BURUK,
    BATAS_BAWAH_Y_EFISIENSI,
    METODE,
    N_STARTUP_OPTUNA,
    WARNA_METODE,
)
from ui.tampilan import grafik_distribusi_efisiensi


def _df_trial(nilai_f1: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trial": list(range(1, len(nilai_f1) + 1)),
            "val_f1": nilai_f1,
        }
    )


def test_ringkasan_efisiensi_contoh_hitung_tangan() -> None:
    # Batas inklusif untuk bagus (>= 0,95) dan eksklusif untuk buruk (< 0,85).
    trial = {
        "grid_search": _df_trial([0.80, 0.85, 0.90, 0.95]),  # median=0.875, >=0.95: 1 (25%), <0.85: 1 (25%)
        "random_search": _df_trial([0.70, 0.84, 0.95, 0.96, 0.97]),  # median=0.95, >=0.95: 3 (60%), <0.85: 2 (40%)
        "optuna_tpe": _df_trial([0.95, 0.96, 0.97, 0.98]),  # median=0.965, >=0.95: 4 (100%), <0.85: 0 (0%)
    }
    hasil = ringkasan_efisiensi_trial(trial).set_index("metode")

    g = hasil.loc["grid_search"]
    assert g["n_trial"] == 4
    assert g["median_val_f1"] == pytest.approx(0.875)
    assert g["jumlah_bagus"] == 1 and g["persen_bagus"] == pytest.approx(25.0)
    assert g["jumlah_buruk"] == 1 and g["persen_buruk"] == pytest.approx(25.0)

    r = hasil.loc["random_search"]
    assert r["n_trial"] == 5
    assert r["median_val_f1"] == pytest.approx(0.95)
    assert r["jumlah_bagus"] == 3 and r["persen_bagus"] == pytest.approx(60.0)
    assert r["jumlah_buruk"] == 2 and r["persen_buruk"] == pytest.approx(40.0)

    o = hasil.loc["optuna_tpe"]
    assert o["n_trial"] == 4
    assert o["median_val_f1"] == pytest.approx(0.965)
    assert o["jumlah_bagus"] == 4 and o["persen_bagus"] == pytest.approx(100.0)
    assert o["jumlah_buruk"] == 0 and o["persen_buruk"] == pytest.approx(0.0)


def test_ringkasan_efisiensi_konsisten_dengan_artefak_asli(artefak: Artefak) -> None:
    hasil = ringkasan_efisiensi_trial(artefak.trial).set_index("metode")
    assert list(hasil.index) == list(METODE)
    for m in METODE:
        v = artefak.trial[m]["val_f1"].to_numpy(dtype=float)
        r = hasil.loc[m]
        assert r["n_trial"] == len(v)
        assert r["median_val_f1"] == pytest.approx(float(np.median(v)))
        assert r["jumlah_bagus"] == int((v >= AMBANG_F1_BAGUS).sum())
        assert r["persen_bagus"] == pytest.approx(float((v >= AMBANG_F1_BAGUS).mean() * 100.0))
        assert r["persen_buruk"] == pytest.approx(float((v < AMBANG_F1_BURUK).mean() * 100.0))


def test_ringkasan_efisiensi_menolak_metode_kurang_atau_kosong() -> None:
    with pytest.raises(ValueError, match="optuna_tpe"):
        ringkasan_efisiensi_trial(
            {"grid_search": _df_trial([0.9]), "random_search": _df_trial([0.9])}
        )
    with pytest.raises(ValueError, match="kosong"):
        ringkasan_efisiensi_trial(
            {
                "grid_search": _df_trial([]),
                "random_search": _df_trial([0.9]),
                "optuna_tpe": _df_trial([0.9]),
            }
        )


def test_ringkasan_seed_pencarian_kosong_bila_tanpa_berkas_tambahan() -> None:
    utama = {"random_search": _df_trial([0.90, 0.96]), "optuna_tpe": _df_trial([0.95, 0.97])}
    hasil = ringkasan_seed_pencarian(utama, 42, {})
    assert hasil.empty


def test_ringkasan_seed_pencarian_dengan_seed7_dan_seed99() -> None:
    # 12 trial: 10 startup awal + 2 trial terpandu untuk menguji N_STARTUP_OPTUNA
    utama = {
        "random_search": _df_trial([0.80] * 10 + [0.96, 0.97]),
        "optuna_tpe": _df_trial([0.80] * N_STARTUP_OPTUNA + [0.96, 0.97]),
    }
    tambahan = {
        ("random_search", 7): _df_trial([0.95] * 6 + [0.80] * 6),
        ("random_search", 99): _df_trial([0.96] * 3 + [0.90] * 9),
        ("optuna_tpe", 7): _df_trial([0.90] * N_STARTUP_OPTUNA + [0.95, 0.80]),
        ("optuna_tpe", 99): _df_trial([0.96] * 12),
    }
    hasil = ringkasan_seed_pencarian(utama, 42, tambahan)
    assert list(zip(hasil["metode"], hasil["seed_pencarian"])) == [
        ("random_search", 42),
        ("random_search", 7),
        ("random_search", 99),
        ("optuna_tpe", 42),
        ("optuna_tpe", 7),
        ("optuna_tpe", 99),
    ]
    indeks = hasil.set_index(["metode", "seed_pencarian"])
    assert indeks.loc[("random_search", 7), "persen_bagus"] == pytest.approx(50.0)
    assert math.isnan(float(indeks.loc[("random_search", 42), "persen_bagus_terpandu"]))
    assert indeks.loc[("optuna_tpe", 42), "persen_bagus_terpandu"] == pytest.approx(100.0)
    assert indeks.loc[("optuna_tpe", 7), "persen_bagus_terpandu"] == pytest.approx(50.0)
    assert indeks.loc[("optuna_tpe", 99), "persen_bagus"] == pytest.approx(100.0)


def test_grafik_distribusi_efisiensi_sumbu_y_dan_warna(artefak: Artefak) -> None:
    fig = grafik_distribusi_efisiensi(artefak.trial)
    assert len(fig.data) == len(METODE)
    for jejak, m in zip(fig.data, METODE):
        assert jejak.marker.color == WARNA_METODE[m]
    assert list(fig.layout.yaxis.range) == [BATAS_BAWAH_Y_EFISIENSI, 1.0]
    assert "48" in fig.layout.title.subtitle.text
    assert "trial_*.csv" in fig.layout.title.subtitle.text
