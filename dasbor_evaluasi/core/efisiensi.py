"""Perhitungan efisiensi pencarian hyperparameter dari berkas trial_*.csv.

Modul ini tidak mengimpor streamlit dan tidak memuat angka hasil penelitian.
Seluruh angka dihitung dari DataFrame trial yang sudah divalidasi oleh
``core.artifacts``.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from core.konstanta import (
    AMBANG_F1_BAGUS,
    AMBANG_F1_BURUK,
    METODE,
    METODE_SEED_TAMBAHAN,
    N_STARTUP_OPTUNA,
    SEED_PENCARIAN_TAMBAHAN,
)

KOLOM_RINGKASAN_SEED: tuple[str, ...] = (
    "metode",
    "seed_pencarian",
    "n_trial",
    "jumlah_bagus",
    "persen_bagus",
    "median_val_f1",
    "persen_buruk",
    "persen_bagus_terpandu",
)


def _hitung_baris_trial(
    df: pd.DataFrame, ambang_bagus: float, ambang_buruk: float
) -> dict[str, int | float]:
    nilai = df["val_f1"].to_numpy(dtype=float)
    if len(nilai) == 0:
        raise ValueError("DataFrame trial tidak boleh kosong")
    bagus = nilai >= ambang_bagus
    buruk = nilai < ambang_buruk
    return {
        "n_trial": int(len(nilai)),
        "median_val_f1": float(np.median(nilai)),
        "jumlah_bagus": int(np.sum(bagus)),
        "persen_bagus": float(np.mean(bagus) * 100.0),
        "jumlah_buruk": int(np.sum(buruk)),
        "persen_buruk": float(np.mean(buruk) * 100.0),
    }


def ringkasan_efisiensi_trial(
    trial: Mapping[str, pd.DataFrame],
    ambang_bagus: float = AMBANG_F1_BAGUS,
    ambang_buruk: float = AMBANG_F1_BURUK,
) -> pd.DataFrame:
    """Ringkasan efisiensi per metode dari berkas trial_*.csv utama.

    Kolom: ``metode``, ``n_trial``, ``median_val_f1``, ``jumlah_bagus``,
    ``persen_bagus``, ``jumlah_buruk``, ``persen_buruk``.
    """
    baris = []
    for m in METODE:
        if m not in trial:
            raise ValueError(f"data trial untuk metode '{m}' tidak tersedia")
        baris.append({"metode": m, **_hitung_baris_trial(trial[m], ambang_bagus, ambang_buruk)})
    return pd.DataFrame(baris)


def ringkasan_seed_pencarian(
    trial_utama: Mapping[str, pd.DataFrame],
    seed_utama: int,
    trial_tambahan: Mapping[tuple[str, int], pd.DataFrame],
    ambang_bagus: float = AMBANG_F1_BAGUS,
    ambang_buruk: float = AMBANG_F1_BURUK,
    n_startup_optuna: int = N_STARTUP_OPTUNA,
) -> pd.DataFrame:
    """Ringkasan persen trial >= ambang per seed pencarian untuk Random Search dan Optuna.

    Mengembalikan DataFrame kosong bila ``trial_tambahan`` kosong.
    Untuk Optuna, juga menghitung persen trial >= ``ambang_bagus`` pada fase
    terpandu (setelah ``n_startup_optuna`` trial acak awal).
    """
    if not trial_tambahan:
        return pd.DataFrame(columns=list(KOLOM_RINGKASAN_SEED))

    baris = []
    for m in METODE_SEED_TAMBAHAN:
        seed_tersedia = [s for s in SEED_PENCARIAN_TAMBAHAN if (m, s) in trial_tambahan]
        seed_lain = sorted(
            s for (mm, s) in trial_tambahan if mm == m and s not in SEED_PENCARIAN_TAMBAHAN
        )
        urutan_run: list[tuple[int, pd.DataFrame]] = [(seed_utama, trial_utama[m])]
        for s in (*seed_tersedia, *seed_lain):
            urutan_run.append((s, trial_tambahan[(m, s)]))

        for s, df in urutan_run:
            stat = _hitung_baris_trial(df, ambang_bagus, ambang_buruk)
            terpandu = float("nan")
            if m == "optuna_tpe":
                nilai_lanjut = df["val_f1"].to_numpy(dtype=float)[n_startup_optuna:]
                if len(nilai_lanjut) > 0:
                    terpandu = float(np.mean(nilai_lanjut >= ambang_bagus) * 100.0)
            baris.append(
                {
                    "metode": m,
                    "seed_pencarian": int(s),
                    "n_trial": stat["n_trial"],
                    "jumlah_bagus": stat["jumlah_bagus"],
                    "persen_bagus": stat["persen_bagus"],
                    "median_val_f1": stat["median_val_f1"],
                    "persen_buruk": stat["persen_buruk"],
                    "persen_bagus_terpandu": terpandu,
                }
            )
    return pd.DataFrame(baris, columns=list(KOLOM_RINGKASAN_SEED))
