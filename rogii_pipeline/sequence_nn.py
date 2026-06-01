"""Fold-safe anchored sequence CNN/TCN experiments for ROGII v2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd


TargetMode = Literal["absolute", "residual_anchor", "residual_candidate"]


@dataclass(frozen=True)
class SequenceNNConfig:
    feature_columns: tuple[str, ...] = (
        "MD",
        "X",
        "Y",
        "Z",
        "GR",
        "TVT_input_safe",
        "is_post_ps",
        "rows_from_ps",
        "md_since_ps",
        "anchor_tvt",
        "md_from_anchor",
        "x_from_anchor",
        "y_from_anchor",
        "z_from_anchor",
        "gr_from_anchor",
    )
    hidden_channels: int = 48
    kernel_size: int = 5
    epochs: int = 20
    learning_rate: float = 1e-3
    batch_size: int = 2
    patience: int = 5
    seed: int = 42
    weight_decay: float = 1e-4
    num_layers: int = 4


@dataclass(frozen=True)
class SequenceNormalizer:
    feature_mean: dict[str, float]
    feature_std: dict[str, float]
    target_mean: float
    target_std: float


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except Exception:
        return False
    return True


def require_torch() -> None:
    try:
        import torch  # noqa: F401
    except Exception as exc:
        raise RuntimeError(f"PyTorch is required for seq_debug: {exc}") from exc


class WellSequenceDataset:
    """Per-well sequence dataset with dynamic padding in collate."""

    def __init__(
        self,
        frames: list[pd.DataFrame],
        *,
        feature_columns: tuple[str, ...],
        target_mode: TargetMode,
        normalizer: SequenceNormalizer,
        base_prediction_col: str | None = None,
    ) -> None:
        self.frames = [f.reset_index(drop=True).copy() for f in frames]
        self.feature_columns = feature_columns
        self.target_mode = target_mode
        self.normalizer = normalizer
        self.base_prediction_col = base_prediction_col
        self.items = [self._make_item(frame) for frame in self.frames]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]

    def _make_item(self, frame: pd.DataFrame) -> dict[str, Any]:
        missing = [c for c in self.feature_columns if c not in frame.columns]
        if missing:
            raise KeyError(f"Missing sequence feature columns: {missing}")
        if "TVT" not in frame.columns:
            raise KeyError("Sequence training requires TVT label column.")
        if "is_post_ps" not in frame.columns:
            raise KeyError("Sequence training requires is_post_ps mask column.")

        values = frame.loc[:, self.feature_columns].astype(float).replace([np.inf, -np.inf], np.nan)
        values = values.interpolate(limit_direction="both").fillna(values.median(numeric_only=True))
        for col in self.feature_columns:
            values[col] = values[col].fillna(float(self.normalizer.feature_mean[col]))
            values[col] = (values[col] - float(self.normalizer.feature_mean[col])) / float(self.normalizer.feature_std[col])

        y_abs = frame["TVT"].astype(float).to_numpy(np.float32)
        base = np.zeros(len(frame), dtype=np.float32)
        if self.target_mode == "residual_anchor":
            base = frame["anchor_constant"].astype(float).to_numpy(np.float32)
        elif self.target_mode == "residual_candidate":
            if self.base_prediction_col is None or self.base_prediction_col not in frame.columns:
                raise KeyError("residual_candidate requires an existing base_prediction_col.")
            base = frame[self.base_prediction_col].astype(float).to_numpy(np.float32)

        target = y_abs - base if self.target_mode != "absolute" else y_abs
        target_norm = (target - self.normalizer.target_mean) / self.normalizer.target_std
        loss_mask = frame["is_post_ps"].astype(bool).to_numpy() & np.isfinite(target_norm)
        valid_mask = np.ones(len(frame), dtype=bool)
        return {
            "well": str(frame["well"].iloc[0]),
            "id": (
                frame["id"].astype(str).to_numpy()
                if "id" in frame.columns
                else np.array([f"{frame['well'].iloc[0]}_{i}" for i in range(len(frame))], dtype=object)
            ),
            "md": frame["MD"].astype(float).to_numpy(np.float32),
            "truth": y_abs.astype(np.float32),
            "base": base.astype(np.float32),
            "x": values.to_numpy(np.float32).T,
            "target_norm": target_norm.astype(np.float32),
            "loss_mask": loss_mask.astype(bool),
            "valid_mask": valid_mask,
        }


def collate_well_sequences(batch: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    max_len = max(item["x"].shape[1] for item in batch)
    n_features = batch[0]["x"].shape[0]
    bsz = len(batch)
    x = np.zeros((bsz, n_features, max_len), dtype=np.float32)
    y = np.zeros((bsz, max_len), dtype=np.float32)
    loss_mask = np.zeros((bsz, max_len), dtype=bool)
    valid_mask = np.zeros((bsz, max_len), dtype=bool)
    base = np.zeros((bsz, max_len), dtype=np.float32)
    truth = np.zeros((bsz, max_len), dtype=np.float32)
    wells: list[str] = []
    ids: list[np.ndarray] = []
    md: list[np.ndarray] = []
    lengths: list[int] = []
    for i, item in enumerate(batch):
        n = item["x"].shape[1]
        x[i, :, :n] = item["x"]
        y[i, :n] = item["target_norm"]
        loss_mask[i, :n] = item["loss_mask"]
        valid_mask[i, :n] = item["valid_mask"]
        base[i, :n] = item["base"]
        truth[i, :n] = item["truth"]
        wells.append(item["well"])
        ids.append(item["id"])
        md.append(item["md"])
        lengths.append(n)
    return {
        "x": torch.from_numpy(x),
        "y": torch.from_numpy(y),
        "loss_mask": torch.from_numpy(loss_mask),
        "valid_mask": torch.from_numpy(valid_mask),
        "base": torch.from_numpy(base),
        "truth": torch.from_numpy(truth),
        "wells": wells,
        "ids": ids,
        "md": md,
        "lengths": lengths,
    }


def build_normalizer(
    frames: list[pd.DataFrame],
    *,
    feature_columns: tuple[str, ...],
    target_mode: TargetMode,
    base_prediction_col: str | None = None,
) -> SequenceNormalizer:
    feature_parts = []
    target_parts = []
    for frame in frames:
        feature_parts.append(frame.loc[:, feature_columns].astype(float))
        mask = frame["is_post_ps"].astype(bool).to_numpy()
        y = frame["TVT"].astype(float).to_numpy(np.float64)
        if target_mode == "residual_anchor":
            y = y - frame["anchor_constant"].astype(float).to_numpy(np.float64)
        elif target_mode == "residual_candidate":
            if base_prediction_col is None or base_prediction_col not in frame.columns:
                raise KeyError("residual_candidate requires base_prediction_col.")
            y = y - frame[base_prediction_col].astype(float).to_numpy(np.float64)
        target_parts.append(pd.Series(y[mask]))
    features = pd.concat(feature_parts, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    feature_mean = features.mean(numeric_only=True).fillna(0.0)
    feature_std = features.std(numeric_only=True).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(lower=1e-6)
    target = pd.concat(target_parts, ignore_index=True).replace([np.inf, -np.inf], np.nan).dropna()
    if target.empty:
        raise ValueError("No masked post-PS targets available for sequence normalization.")
    target_std = float(target.std())
    if not np.isfinite(target_std) or target_std < 1e-6:
        target_std = 1.0
    return SequenceNormalizer(
        feature_mean={c: float(feature_mean[c]) for c in feature_columns},
        feature_std={c: float(feature_std[c]) for c in feature_columns},
        target_mean=float(target.mean()),
        target_std=target_std,
    )


class TemporalConvNet:
    def __init__(self, n_features: int, config: SequenceNNConfig) -> None:
        import torch
        from torch import nn

        layers: list[nn.Module] = []
        channels = int(config.hidden_channels)
        in_ch = n_features
        for i in range(int(config.num_layers)):
            dilation = 2**i
            padding = dilation * (int(config.kernel_size) - 1) // 2
            layers.append(nn.Conv1d(in_ch, channels, int(config.kernel_size), padding=padding, dilation=dilation))
            layers.append(nn.GELU())
            layers.append(nn.BatchNorm1d(channels))
            in_ch = channels
        layers.append(nn.Conv1d(in_ch, 1, 1))
        self.module = nn.Sequential(*layers)
        self.torch = torch

    def __call__(self, x: Any) -> Any:
        return self.module(x).squeeze(1)

    def parameters(self) -> Any:
        return self.module.parameters()

    def train(self) -> None:
        self.module.train()

    def eval(self) -> None:
        self.module.eval()

    def state_dict(self) -> dict[str, Any]:
        return self.module.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.module.load_state_dict(state)


def train_sequence_fold(
    train_frames: list[pd.DataFrame],
    valid_frames: list[pd.DataFrame],
    *,
    feature_columns: tuple[str, ...],
    target_mode: TargetMode,
    config: SequenceNNConfig,
    base_prediction_col: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    require_torch()
    import torch
    from torch.utils.data import DataLoader

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    normalizer = build_normalizer(
        train_frames,
        feature_columns=feature_columns,
        target_mode=target_mode,
        base_prediction_col=base_prediction_col,
    )
    train_ds = WellSequenceDataset(
        train_frames,
        feature_columns=feature_columns,
        target_mode=target_mode,
        normalizer=normalizer,
        base_prediction_col=base_prediction_col,
    )
    valid_ds = WellSequenceDataset(
        valid_frames,
        feature_columns=feature_columns,
        target_mode=target_mode,
        normalizer=normalizer,
        base_prediction_col=base_prediction_col,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=max(1, int(config.batch_size)),
        shuffle=True,
        collate_fn=collate_well_sequences,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=max(1, int(config.batch_size)),
        shuffle=False,
        collate_fn=collate_well_sequences,
    )
    model = TemporalConvNet(len(feature_columns), config)
    opt = torch.optim.AdamW(model.parameters(), lr=float(config.learning_rate), weight_decay=float(config.weight_decay))
    best_state: dict[str, Any] | None = None
    best_rmse = float("inf")
    best_epoch = -1
    stale = 0
    train_losses: list[float] = []
    valid_rmses: list[float] = []
    for epoch in range(max(1, int(config.epochs))):
        model.train()
        epoch_losses = []
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            pred = model(batch["x"])
            mask = batch["loss_mask"]
            if not bool(mask.any()):
                continue
            loss = ((pred[mask] - batch["y"][mask]) ** 2).mean()
            loss.backward()
            opt.step()
            epoch_losses.append(float(loss.detach().cpu().item()))
        train_losses.append(float(np.mean(epoch_losses)) if epoch_losses else float("nan"))
        pred_df = predict_sequence_loader(model, valid_loader, normalizer, target_mode)
        val_rmse = _masked_rmse(pred_df["TVT"].to_numpy(), pred_df["pred_tvt"].to_numpy())
        valid_rmses.append(val_rmse)
        if val_rmse + 1e-9 < best_rmse:
            best_rmse = val_rmse
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= int(config.patience):
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    pred_df = predict_sequence_loader(model, valid_loader, normalizer, target_mode)
    diagnostics = {
        "best_epoch": int(best_epoch),
        "best_valid_rmse": float(best_rmse),
        "epochs_ran": int(len(valid_rmses)),
        "train_losses": train_losses,
        "valid_rmses": valid_rmses,
        "target_mean": float(normalizer.target_mean),
        "target_std": float(normalizer.target_std),
        "feature_columns": list(feature_columns),
    }
    return pred_df, diagnostics


def predict_sequence_loader(
    model: TemporalConvNet,
    loader: Any,
    normalizer: SequenceNormalizer,
    target_mode: TargetMode,
) -> pd.DataFrame:
    import torch

    model.eval()
    rows: list[pd.DataFrame] = []
    with torch.no_grad():
        for batch in loader:
            pred_norm = model(batch["x"]).detach().cpu().numpy()
            base = batch["base"].detach().cpu().numpy()
            truth = batch["truth"].detach().cpu().numpy()
            for i, well in enumerate(batch["wells"]):
                n = int(batch["lengths"][i])
                pred_target = pred_norm[i, :n] * normalizer.target_std + normalizer.target_mean
                pred_abs = pred_target if target_mode == "absolute" else pred_target + base[i, :n]
                ids = batch["ids"][i]
                md = batch["md"][i]
                frame = pd.DataFrame(
                    {
                        "id": ids[:n],
                        "well": well,
                        "MD": md[:n],
                        "is_post_ps": batch["loss_mask"][i, :n].detach().cpu().numpy().astype(bool),
                        "TVT": truth[i, :n],
                        "base_tvt": base[i, :n],
                        "pred_tvt": pred_abs.astype(np.float64),
                    }
                )
                rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def _masked_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not mask.any():
        return float("nan")
    return float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2)))


def train_tiny_sequence_nn(
    frame: pd.DataFrame,
    config: SequenceNNConfig | None = None,
) -> dict[str, Any]:
    """Compatibility smoke helper; not used for medium evidence."""

    cfg = config or SequenceNNConfig(epochs=1, patience=1)
    try:
        require_torch()
    except Exception as exc:
        return {"status": "skipped", "reason": str(exc)}
    if "well" not in frame.columns:
        return {"status": "skipped", "reason": "No well column available."}
    frames = [g.reset_index(drop=True) for _, g in frame.groupby("well", sort=False)]
    if len(frames) < 2:
        return {"status": "skipped", "reason": "Need at least two wells."}
    train_frames = frames[:-1]
    valid_frames = frames[-1:]
    feature_cols = tuple(c for c in cfg.feature_columns if c in frame.columns)
    try:
        pred, diag = train_sequence_fold(
            train_frames,
            valid_frames,
            feature_columns=feature_cols,
            target_mode="absolute",
            config=cfg,
        )
    except Exception as exc:
        return {"status": "skipped", "reason": str(exc)}
    return {
        "status": "ok",
        "epochs": int(diag["epochs_ran"]),
        "final_valid_rmse": _masked_rmse(pred["TVT"].to_numpy(), pred["pred_tvt"].to_numpy()),
        "n_wells": len(frames),
        "feature_columns": list(feature_cols),
    }
