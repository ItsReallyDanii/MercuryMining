"""SunnyWu-derived PF/beam feature generation for local smoke experiments.

This module ports method logic, not public outputs. It uses only test-computable
well data: MD, Z, GR, pre-PS TVT_input, and typewell TVT/GR.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

PostPSZMode = Literal["keep", "freeze", "linear", "drop"]

FEATURE_VERSION = "2026-06-01-sunny-pf-v1"
FIRST_PASS_FEATURES = [
    "sunny_pf_tvt",
    "sunny_pf_delta_from_anchor",
    "sunny_pf_path_slope",
    "sunny_pf_path_curvature",
    "sunny_pf_path_std",
    "sunny_pf_loglik_best",
    "sunny_beam_tvt_mean",
    "sunny_beam_tvt_std",
    "sunny_pf_minus_beam",
    "sunny_pf_minus_beam_abs",
    "sunny_pf_nan_gr_fraction_post",
]
PF_FEATURES = [
    "sunny_pf_tvt",
    "sunny_pf_delta_from_anchor",
    "sunny_pf_path_slope",
    "sunny_pf_path_curvature",
    "sunny_pf_path_std",
    "sunny_pf_loglik_best",
    "sunny_pf_nan_gr_fraction_post",
]
BEAM_FEATURES = [
    "sunny_beam_tvt_mean",
    "sunny_beam_tvt_std",
]
DISAGREEMENT_FEATURES = [
    "sunny_pf_minus_beam",
    "sunny_pf_minus_beam_abs",
]
DISAGREEMENT_MAG_ONLY_FEATURES = [
    "sunny_pf_minus_beam_abs",
]

BEAM_CONFIGS: tuple[tuple[int, float, float, int], ...] = (
    (10, 20.0, 144.0, 2),
    (10, 8.0, 64.0, 2),
    (8, 35.0, 220.0, 1),
    (10, 14.0, 90.0, 5),
    (20, 4.0, 36.0, 3),
    (12, 12.0, 100.0, 3),
    (15, 25.0, 180.0, 2),
    (20, 30.0, 200.0, 2),
    (15, 10.0, 80.0, 4),
    (25, 6.0, 50.0, 3),
    (10, 40.0, 300.0, 1),
    (12, 18.0, 120.0, 5),
    (30, 8.0, 70.0, 2),
    (10, 50.0, 400.0, 0),
)


@dataclass(frozen=True)
class SunnyPFConfig:
    postps_z_mode: PostPSZMode = "freeze"
    n_particles: int = 256
    n_seeds: int = 16
    seed: int = 42
    init_spread: float = 2.0
    rate_noise: float = 0.01
    likelihood_scale: float = 5.0
    momentum: float = 0.998
    velocity_noise: float = 0.002
    process_noise: float = 0.005
    resample_position_noise: float = 0.1
    resample_rate_noise: float = 0.001
    resample_threshold: float = 0.5


def cache_key(split: str, well: str, cfg: SunnyPFConfig) -> str:
    return (
        f"{FEATURE_VERSION}__{split}__{well}__z-{cfg.postps_z_mode}"
        f"__p{cfg.n_particles}__s{cfg.n_seeds}__seed{cfg.seed}"
    )


def load_well(dataset_root: Path, split: str, well: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_dir = dataset_root / split
    hw_path = split_dir / f"{well}__horizontal_well.csv"
    tw_path = split_dir / f"{well}__typewell.csv"
    if not hw_path.exists() or not tw_path.exists():
        raise FileNotFoundError(f"Missing well files for {split}/{well}: {hw_path}, {tw_path}")
    return pd.read_csv(hw_path), pd.read_csv(tw_path)


def list_wells(dataset_root: Path, split: str, max_wells: int = 0) -> list[str]:
    split_dir = dataset_root / split
    wells = [p.name.split("__")[0] for p in sorted(split_dir.glob("*__horizontal_well.csv"))]
    if max_wells > 0:
        wells = wells[: int(max_wells)]
    return wells


def safe_gradient(values: np.ndarray, x: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if len(values) <= 1:
        return np.zeros(len(values), dtype=np.float64)
    dx = np.gradient(x)
    dx = np.where(np.abs(dx) < 1e-9, 1.0, dx)
    return np.gradient(values) / dx


def effective_z(hw: pd.DataFrame, post_idx: np.ndarray, anchor_pos: int, mode: PostPSZMode) -> np.ndarray:
    z = hw["Z"].to_numpy(np.float64).copy()
    if len(post_idx) == 0:
        return z
    anchor_z = float(z[anchor_pos])
    anchor_md = float(hw["MD"].iloc[anchor_pos])
    if mode == "keep":
        return z
    if mode in {"freeze", "drop"}:
        z[post_idx] = anchor_z
        return z
    if mode == "linear":
        known = hw[hw["TVT_input"].notna()].tail(30)
        if len(known) >= 3:
            md_tail = known["MD"].to_numpy(np.float64)
            z_tail = known["Z"].to_numpy(np.float64)
            dm = np.diff(md_tail)
            dz = np.diff(z_tail)
            mask = np.abs(dm) > 1e-9
            slope = float(np.median(dz[mask] / dm[mask])) if np.any(mask) else 0.0
        else:
            slope = 0.0
        z[post_idx] = anchor_z + slope * (hw["MD"].to_numpy(np.float64)[post_idx] - anchor_md)
        return z
    raise ValueError(f"Unsupported post-PS Z mode: {mode}")


def prepare_typewell(tw: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    tw_s = tw.sort_values("TVT").dropna(subset=["TVT"])
    if tw_s.empty:
        raise ValueError("Typewell has no TVT values.")
    tw_tvt = tw_s["TVT"].to_numpy(np.float64)
    tw_gr_series = tw_s["GR"].astype(float)
    tw_gr = tw_gr_series.fillna(float(tw_gr_series.mean())).to_numpy(np.float64)
    if np.isnan(tw_gr).all():
        tw_gr = np.zeros(len(tw_tvt), dtype=np.float64)
    return tw_tvt, tw_gr


def run_particle_filter_path(
    hw: pd.DataFrame,
    tw_tvt: np.ndarray,
    tw_gr: np.ndarray,
    z_eff: np.ndarray,
    post_idx: np.ndarray,
    cfg: SunnyPFConfig,
    seed: int,
) -> tuple[np.ndarray, float]:
    known = hw[hw["TVT_input"].notna()]
    if len(post_idx) == 0:
        return np.array([], dtype=np.float64), 0.0
    if known.empty:
        anchor = float(np.nanmedian(tw_tvt))
        return np.full(len(post_idx), anchor, dtype=np.float64), 0.0

    last = known.iloc[-1]
    last_tvt = float(last["TVT_input"])
    last_z = float(last["Z"])
    last_md = float(last["MD"])

    known_tvt = known["TVT_input"].to_numpy(np.float64)
    known_gr = known["GR"].interpolate(limit_direction="both").fillna(float(np.nanmean(tw_gr))).to_numpy(np.float64)
    tw_at_known = np.interp(known_tvt, tw_tvt, tw_gr)
    gr_scale = float(np.clip(np.nanstd(known_gr - tw_at_known), 10.0, 60.0))

    tail = known.tail(30)
    dt = np.diff(tail["TVT_input"].to_numpy(np.float64))
    dz = np.diff(tail["Z"].to_numpy(np.float64))
    dm = np.diff(tail["MD"].to_numpy(np.float64))
    mask = dm > 0
    initial_rate = float(np.median((dt + dz)[mask] / dm[mask])) if np.any(mask) else 0.0

    rng = np.random.default_rng(int(seed))
    n = int(cfg.n_particles)
    pos = last_tvt + last_z + float(cfg.init_spread) * rng.standard_normal(n)
    rate = initial_rate + float(cfg.rate_noise) * rng.standard_normal(n)
    weights = np.ones(n, dtype=np.float64) / n
    path = np.empty(len(post_idx), dtype=np.float64)

    md_all = hw["MD"].to_numpy(np.float64)
    gr_interp = hw["GR"].interpolate(limit_direction="both").fillna(float(np.nanmean(tw_gr)))
    gr_all = gr_interp.to_numpy(np.float64)
    prev_md = last_md
    log_lik = 0.0

    for out_i, row_i in enumerate(post_idx):
        md = float(md_all[row_i])
        dm_step = max(md - prev_md, 1.0)
        rate = float(cfg.momentum) * rate + float(cfg.velocity_noise) * rng.standard_normal(n)
        pos = pos + rate * dm_step + float(cfg.process_noise) * rng.standard_normal(n)
        tvt_p = pos - float(z_eff[row_i])
        tvt_p = np.clip(tvt_p, tw_tvt[0] - 100.0, tw_tvt[-1] + 100.0)
        pos = tvt_p + float(z_eff[row_i])

        expected_gr = np.interp(tvt_p, tw_tvt, tw_gr)
        diff = (float(gr_all[row_i]) - expected_gr) / gr_scale
        likelihood = np.exp(-0.5 * np.minimum(diff**2, 600.0))
        likelihood = np.maximum(likelihood, 1e-300)
        avg_likelihood = float((weights * likelihood).sum())
        log_lik += float(np.log(max(avg_likelihood, 1e-300)))
        weights = weights * likelihood
        weight_sum = float(weights.sum())
        weights = weights / weight_sum if weight_sum > 0 else np.ones(n, dtype=np.float64) / n

        n_eff = 1.0 / float((weights**2).sum())
        if n_eff < float(cfg.resample_threshold) * n:
            cum = np.cumsum(weights)
            u0 = rng.uniform(0.0, 1.0 / n)
            idx = np.clip(np.searchsorted(cum, u0 + np.arange(n) / n), 0, n - 1)
            pos = pos[idx] + float(cfg.resample_position_noise) * rng.standard_normal(n)
            rate = rate[idx] + float(cfg.resample_rate_noise) * rng.standard_normal(n)
            weights = np.ones(n, dtype=np.float64) / n

        path[out_i] = float(np.dot(weights, pos - float(z_eff[row_i])))
        prev_md = md

    return path, float(log_lik)


def run_pf_ensemble(
    hw: pd.DataFrame,
    tw_tvt: np.ndarray,
    tw_gr: np.ndarray,
    z_eff: np.ndarray,
    post_idx: np.ndarray,
    cfg: SunnyPFConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    paths: list[np.ndarray] = []
    logliks: list[float] = []
    for i in range(int(cfg.n_seeds)):
        path, log_lik = run_particle_filter_path(
            hw=hw,
            tw_tvt=tw_tvt,
            tw_gr=tw_gr,
            z_eff=z_eff,
            post_idx=post_idx,
            cfg=cfg,
            seed=int(cfg.seed) + i,
        )
        paths.append(path)
        logliks.append(log_lik)
    path_arr = np.vstack(paths)
    loglik_arr = np.asarray(logliks, dtype=np.float64)
    centered = loglik_arr - float(np.max(loglik_arr))
    weights = np.exp(centered / float(cfg.likelihood_scale))
    weights = weights / float(weights.sum()) if float(weights.sum()) > 0 else np.ones_like(weights) / len(weights)
    weighted = (weights[:, None] * path_arr).sum(axis=0)
    return weighted, path_arr, loglik_arr


def beam_search(hgr: np.ndarray, tw_tvt: np.ndarray, tw_gr: np.ndarray, last_tvt: float, bs: int, mc: float, es: float) -> np.ndarray:
    n = len(hgr)
    nt = len(tw_tvt)
    if n == 0:
        return np.array([], dtype=np.float64)
    start_idx = int(np.argmin(np.abs(tw_tvt - last_tvt)))
    moves = np.array([-2, -1, 0, 1, 2], dtype=np.int64)
    move_cost = mc * np.array([2.0, 1.0, 0.0, 1.0, 2.0])
    bidx = np.full(int(bs), start_idx, dtype=np.int64)
    bcost = np.full(int(bs), np.inf, dtype=np.float64)
    bcost[0] = 0.0
    active = 1
    out = np.zeros(n, dtype=np.float64)

    for step, gr_value in enumerate(hgr):
        next_idx = bidx[:active, None] + moves[None, :]
        clipped = np.clip(next_idx, 0, nt - 1)
        valid = (next_idx >= 0) & (next_idx < nt)
        gr_cost = (float(gr_value) - tw_gr[clipped]) ** 2 / float(es)
        total = bcost[:active, None] + gr_cost + move_cost[None, :]
        total = np.where(valid, total, np.inf)
        flat_idx = next_idx.flatten()[valid.flatten()]
        flat_cost = total.flatten()[valid.flatten()]
        order = np.argsort(flat_cost)
        sorted_idx = flat_idx[order]
        sorted_cost = flat_cost[order]
        _, first = np.unique(sorted_idx, return_index=True)
        uniq_idx = sorted_idx[first]
        uniq_cost = sorted_cost[first]
        keep = min(int(bs), len(uniq_idx))
        top = np.argpartition(uniq_cost, min(keep - 1, len(uniq_cost) - 1))[:keep]
        top = top[np.argsort(uniq_cost[top])]
        bidx[:keep] = uniq_idx[top]
        bcost[:keep] = uniq_cost[top]
        if keep < int(bs):
            bidx[keep:] = bidx[keep - 1]
            bcost[keep:] = np.inf
        active = keep
        out[step] = tw_tvt[bidx[0]]
    return out


def run_beam_paths(hw: pd.DataFrame, tw_tvt: np.ndarray, tw_gr: np.ndarray, post_idx: np.ndarray) -> np.ndarray:
    if len(post_idx) == 0:
        return np.empty((len(BEAM_CONFIGS), 0), dtype=np.float64)
    known = hw[hw["TVT_input"].notna()]
    last_tvt = float(known.iloc[-1]["TVT_input"]) if not known.empty else float(np.nanmedian(tw_tvt))
    gr_all = hw["GR"].interpolate(limit_direction="both").fillna(float(np.nanmean(tw_gr))).to_numpy(np.float64)
    hgr = gr_all[post_idx]
    paths = [beam_search(hgr, tw_tvt, tw_gr, last_tvt, bs, mc, es) for bs, mc, es, _ in BEAM_CONFIGS]
    return np.vstack(paths)


def compute_well_features(dataset_root: Path, split: str, well: str, cfg: SunnyPFConfig) -> pd.DataFrame:
    hw, tw = load_well(dataset_root, split, well)
    if not {"MD", "Z", "GR", "TVT_input"}.issubset(hw.columns):
        raise KeyError(f"Horizontal well {well} is missing required columns.")
    if not {"TVT", "GR"}.issubset(tw.columns):
        raise KeyError(f"Typewell {well} is missing required columns.")

    known_mask = hw["TVT_input"].notna().to_numpy()
    post_mask = ~known_mask
    post_idx = np.flatnonzero(post_mask)
    if len(post_idx) == 0:
        return pd.DataFrame(columns=["id", "well", "row_idx", *FIRST_PASS_FEATURES])

    known_idx = np.flatnonzero(known_mask)
    anchor_pos = int(known_idx[-1]) if len(known_idx) else 0
    anchor_tvt = float(hw["TVT_input"].iloc[anchor_pos]) if len(known_idx) else float("nan")
    z_eff = effective_z(hw, post_idx, anchor_pos, cfg.postps_z_mode)
    tw_tvt, tw_gr = prepare_typewell(tw)
    pf_tvt, pf_paths, logliks = run_pf_ensemble(hw, tw_tvt, tw_gr, z_eff, post_idx, cfg)
    beam_paths = run_beam_paths(hw, tw_tvt, tw_gr, post_idx)
    beam_mean = beam_paths.mean(axis=0) if beam_paths.size else np.full(len(post_idx), np.nan)
    beam_std = beam_paths.std(axis=0) if beam_paths.size else np.full(len(post_idx), np.nan)
    md_post = hw["MD"].to_numpy(np.float64)[post_idx]
    pf_slope = safe_gradient(pf_tvt, md_post)
    pf_curvature = safe_gradient(pf_slope, md_post)
    pf_std = pf_paths.std(axis=0)
    nan_gr_fraction_post = float(hw["GR"].iloc[post_idx].isna().mean())
    pf_minus_beam = pf_tvt - beam_mean

    out = pd.DataFrame(
        {
            "id": [f"{well}_{int(i)}" for i in post_idx],
            "well": str(well),
            "row_idx": post_idx.astype(np.int64),
            "sunny_pf_tvt": pf_tvt,
            "sunny_pf_delta_from_anchor": pf_tvt - anchor_tvt,
            "sunny_pf_path_slope": pf_slope,
            "sunny_pf_path_curvature": pf_curvature,
            "sunny_pf_path_std": pf_std,
            "sunny_pf_loglik_best": float(np.max(logliks)) if len(logliks) else 0.0,
            "sunny_beam_tvt_mean": beam_mean,
            "sunny_beam_tvt_std": beam_std,
            "sunny_pf_minus_beam": pf_minus_beam,
            "sunny_pf_minus_beam_abs": np.abs(pf_minus_beam),
            "sunny_pf_nan_gr_fraction_post": nan_gr_fraction_post,
        }
    )
    return out


def compute_or_load_well_features(
    dataset_root: Path,
    split: str,
    well: str,
    cache_dir: Path,
    cfg: SunnyPFConfig,
) -> tuple[pd.DataFrame, bool]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = cache_key(split, well, cfg)
    csv_path = cache_dir / f"{key}.csv"
    meta_path = cache_dir / f"{key}.json"
    if csv_path.exists():
        return pd.read_csv(csv_path, dtype={"id": str, "well": str}), True
    df = compute_well_features(dataset_root, split, well, cfg)
    df.to_csv(csv_path, index=False)
    meta_path.write_text(
        json.dumps(
            {
                "feature_version": FEATURE_VERSION,
                "split": split,
                "well": well,
                "config": asdict(cfg),
                "rows": int(len(df)),
                "features": FIRST_PASS_FEATURES,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return df, False


def build_sunny_feature_frame(
    dataset_root: Path,
    wells: list[str],
    cache_dir: Path,
    cfg: SunnyPFConfig,
    split: str = "train",
) -> tuple[pd.DataFrame, dict[str, int]]:
    frames: list[pd.DataFrame] = []
    hits = 0
    misses = 0
    for well in wells:
        df, hit = compute_or_load_well_features(dataset_root, split, well, cache_dir, cfg)
        frames.append(df)
        hits += int(hit)
        misses += int(not hit)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["id", "well", *FIRST_PASS_FEATURES])
    return out, {"cache_hits": hits, "cache_misses": misses, "wells": len(wells)}
