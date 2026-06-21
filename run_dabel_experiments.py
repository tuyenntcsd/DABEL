"""
Run/reproduce DABEL experimental evaluation.

Expected files in --data_dir:
  original_train.csv, original_test.csv
  train_SFS.csv, test_SFS.csv, X_test_SFS.csv, y_test_SFS.csv
  TGAN_dataset.csv
  FDM_DS_X_train.csv, FDM_DS_y_train.csv
  CFM_DS_X_train.csv, CFM_DS_y_train.csv

Outputs in --out_dir:
  results_corrected.csv          # metrics with sklearn-standard order: y_true, y_pred
  results_legacy_reversed.csv    # optional metrics with old reversed order for comparison
  confusion_matrices/*.csv
  predictions/*.csv
  trained_models/*.joblib        # if --save_models

Author: rewritten for DABEL reproducibility.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder

try:
    from xgboost import XGBClassifier
except Exception as exc:  # pragma: no cover
    raise RuntimeError("Please install xgboost: pip install xgboost") from exc


SEED = 0
LABEL_COL = "Label"


@dataclass
class Scenario:
    name: str
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    weights: Optional[Dict[str, float]] = None
    n_estimators: Optional[Dict[str, int]] = None


# PWEL weights found in original notebooks / user-supplied code.
DEFAULT_WEIGHTS = {
    "S3_TGAN": {"XGB": 0.003, "ET": 0.872, "RF": 0.125},
    "S3_FDM": {"XGB": 0.005, "ET": 0.970, "RF": 0.025},
    "S3_CFM": {"XGB": 0.001, "ET": 0.035, "RF": 0.964},
}

# n_estimators extracted from the original notebooks.
DEFAULT_N_ESTIMATORS = {
    "S1_ORIGINAL": {"ET": 10, "RF": 10},
    "S2_SFS": {"ET": 10, "RF": 10},
    "S3_TGAN": {"ET": 27, "RF": 11},
    "S3_FDM": {"ET": 32, "RF": 21},
    "S3_CFM": {"ET": 20, "RF": 28},
}


def ensure_dirs(out_dir: Path) -> None:
    for sub in ["confusion_matrices", "predictions", "trained_models"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)


def read_csv_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path)


def normalize_y(y) -> np.ndarray:
    """Convert y to 1D numpy array. Handles csv columns named '0'."""
    if isinstance(y, pd.DataFrame):
        if y.shape[1] != 1:
            raise ValueError(f"Expected one target column, got shape {y.shape}")
        y = y.iloc[:, 0]
    if isinstance(y, pd.Series):
        y = y.to_numpy()
    y = np.asarray(y).ravel()
    # labels in generated datasets are sometimes float-like strings/numbers.
    try:
        if np.all(pd.notna(y)):
            y_float = y.astype(float)
            if np.allclose(y_float, np.round(y_float)):
                return np.round(y_float).astype(int)
    except Exception:
        pass
    return y


def split_xy(df: pd.DataFrame, label_col: str = LABEL_COL) -> Tuple[pd.DataFrame, np.ndarray]:
    if label_col not in df.columns:
        raise ValueError(f"Column '{label_col}' not found. Columns: {list(df.columns)[:5]}...")
    X = df.drop(columns=[label_col])
    y = normalize_y(df[label_col])
    return X, y


def align_columns(X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    missing_in_test = [c for c in X_train.columns if c not in X_test.columns]
    missing_in_train = [c for c in X_test.columns if c not in X_train.columns]
    if missing_in_test or missing_in_train:
        raise ValueError(
            "Feature columns are not aligned. "
            f"Missing in test: {missing_in_test[:10]}; missing in train: {missing_in_train[:10]}"
        )
    return X_train, X_test[X_train.columns]


def encode_targets(y_train_raw: np.ndarray, y_test_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray, LabelEncoder]:
    """Fit encoder on union to support already-encoded and text labels consistently."""
    le = LabelEncoder()
    le.fit(np.concatenate([y_train_raw, y_test_raw]))
    return le.transform(y_train_raw), le.transform(y_test_raw), le



def encode_with_optional_existing(y_raw: np.ndarray, label_encoder: LabelEncoder) -> np.ndarray:
    """Encode text labels with label_encoder; keep numeric labels as integers.

    Generated FDM/CFM and y_test_SFS are already encoded as 0..K-1,
    while TGAN/train_SFS may contain original string labels.
    """
    y = normalize_y(y_raw)
    if np.issubdtype(np.asarray(y).dtype, np.number):
        return np.asarray(y).astype(int).ravel()
    return label_encoder.transform(y)


def load_scenarios(data_dir: Path, tgan_mode: str = "concat_sfs") -> Dict[str, Scenario]:
    scenarios: Dict[str, Scenario] = {}

    # S1: original 111 features.
    orig_train = read_csv_required(data_dir / "original_train.csv")
    orig_test = read_csv_required(data_dir / "original_test.csv")
    X_tr, y_tr_raw = split_xy(orig_train)
    X_te, y_te_raw = split_xy(orig_test)
    X_tr, X_te = align_columns(X_tr, X_te)
    y_tr, y_te, _ = encode_targets(y_tr_raw, y_te_raw)
    scenarios["S1_ORIGINAL"] = Scenario(
        "S1_ORIGINAL", X_tr, y_tr, X_te, y_te, None, DEFAULT_N_ESTIMATORS["S1_ORIGINAL"]
    )

    # S2: SFS/SHAP-selected features.
    sfs_train = read_csv_required(data_dir / "train_SFS.csv")
    sfs_test = read_csv_required(data_dir / "test_SFS.csv")
    X_tr, y_tr_raw = split_xy(sfs_train)
    X_te, y_te_raw = split_xy(sfs_test)
    X_tr, X_te = align_columns(X_tr, X_te)
    y_tr, y_te, sfs_label_encoder = encode_targets(y_tr_raw, y_te_raw)
    scenarios["S2_SFS"] = Scenario(
        "S2_SFS", X_tr, y_tr, X_te, y_te, None, DEFAULT_N_ESTIMATORS["S2_SFS"]
    )

    # Common SFS test files used by S3 notebooks.
    X_test_sfs = read_csv_required(data_dir / "X_test_SFS.csv")
    y_test_sfs = normalize_y(read_csv_required(data_dir / "y_test_SFS.csv"))

    # S3-TabGAN. The original notebook concatenates train_SFS + generated TGAN.
    tgan = read_csv_required(data_dir / "TGAN_dataset.csv")
    X_tgan, y_tgan_raw = split_xy(tgan)
    if tgan_mode == "concat_sfs":
        X_base, y_base_raw = split_xy(sfs_train)
        X_tr = pd.concat([X_base, X_tgan], ignore_index=True)
        y_tr_raw = np.concatenate([normalize_y(y_base_raw), normalize_y(y_tgan_raw)])
    elif tgan_mode == "generated_only":
        X_tr, y_tr_raw = X_tgan, normalize_y(y_tgan_raw)
    else:
        raise ValueError("tgan_mode must be 'concat_sfs' or 'generated_only'")
    X_tr, X_te = align_columns(X_tr, X_test_sfs)
    y_tr = encode_with_optional_existing(y_tr_raw, sfs_label_encoder)
    y_te = encode_with_optional_existing(y_test_sfs, sfs_label_encoder)
    scenarios["S3_TGAN"] = Scenario(
        "S3_TGAN", X_tr, y_tr, X_te, y_te, DEFAULT_WEIGHTS["S3_TGAN"], DEFAULT_N_ESTIMATORS["S3_TGAN"]
    )

    # S3-FDM.
    X_fdm = read_csv_required(data_dir / "FDM_DS_X_train.csv")
    y_fdm = normalize_y(read_csv_required(data_dir / "FDM_DS_y_train.csv"))
    X_tr, X_te = align_columns(X_fdm, X_test_sfs)
    y_tr = encode_with_optional_existing(y_fdm, sfs_label_encoder)
    y_te = encode_with_optional_existing(y_test_sfs, sfs_label_encoder)
    scenarios["S3_FDM"] = Scenario(
        "S3_FDM", X_tr, y_tr, X_te, y_te, DEFAULT_WEIGHTS["S3_FDM"], DEFAULT_N_ESTIMATORS["S3_FDM"]
    )

    # S3-CFM.
    X_cfm = read_csv_required(data_dir / "CFM_DS_X_train.csv")
    y_cfm = normalize_y(read_csv_required(data_dir / "CFM_DS_y_train.csv"))
    X_tr, X_te = align_columns(X_cfm, X_test_sfs)
    y_tr = encode_with_optional_existing(y_cfm, sfs_label_encoder)
    y_te = encode_with_optional_existing(y_test_sfs, sfs_label_encoder)
    scenarios["S3_CFM"] = Scenario(
        "S3_CFM", X_tr, y_tr, X_te, y_te, DEFAULT_WEIGHTS["S3_CFM"], DEFAULT_N_ESTIMATORS["S3_CFM"]
    )

    return scenarios


def make_models(scenario: Scenario, xgb_device: str = "cpu", xgb_max_depth: int = 128, xgb_n_estimators: int = 100, xgb_n_jobs: int = 1):
    n = scenario.n_estimators or {}
    xgb_params = {
        "max_depth": xgb_max_depth,
        "n_estimators": xgb_n_estimators,
        "objective": "multi:softprob",
        "booster": "gbtree",
        "learning_rate": 0.1,
        "eval_metric": "mlogloss",
        "random_state": SEED,
        "tree_method": "hist",
        "n_jobs": xgb_n_jobs,
    }
    # xgboost >=2 supports device; older versions may ignore or warn.
    if xgb_device:
        xgb_params["device"] = xgb_device

    models = {
        "XGB": XGBClassifier(**xgb_params),
        "ET": ExtraTreesClassifier(
            n_estimators=n.get("ET", 10),
            max_leaf_nodes=15000,
            n_jobs=-1,
            random_state=SEED,
            bootstrap=True,
            criterion="entropy",
        ),
        "RF": RandomForestClassifier(
            n_estimators=n.get("RF", 10),
            max_leaf_nodes=15000,
            n_jobs=-1,
            random_state=SEED,
            bootstrap=True,
            criterion="entropy",
        ),
    }
    return models


def macro_tpr_fpr_from_cm(cm: np.ndarray) -> Tuple[float, float]:
    tprs, fprs = [], []
    total = cm.sum()
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total - tp - fn - fp
        tprs.append(tp / (tp + fn) if (tp + fn) else 0.0)
        fprs.append(fp / (fp + tn) if (fp + tn) else 0.0)
    return float(np.mean(tprs)), float(np.mean(fprs))


def safe_auc(y_true: np.ndarray, proba: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y_true, proba, average="macro", multi_class="ovr"))
    except Exception as exc:
        print(f"[WARN] AUC could not be computed: {exc}")
        return float("nan")


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: Optional[np.ndarray] = None,
    legacy_reversed: bool = False,
) -> Dict[str, float]:
    """Return metrics. legacy_reversed=True mimics the old notebooks."""
    a, b = (y_pred, y_true) if legacy_reversed else (y_true, y_pred)
    cm = confusion_matrix(a, b)
    macro_tpr, macro_fpr = macro_tpr_fpr_from_cm(cm)
    out = {
        "accuracy": float(accuracy_score(a, b)),
        "precision_macro": float(precision_score(a, b, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(a, b, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(a, b, average="macro", zero_division=0)),
        "auc_ovr_macro": safe_auc(y_true, proba) if proba is not None else float("nan"),
        "macro_tpr": macro_tpr,
        "macro_fpr": macro_fpr,
    }
    return out


def save_cm(out_dir: Path, scenario: str, model: str, y_true: np.ndarray, y_pred: np.ndarray, legacy: bool = False) -> None:
    a, b = (y_pred, y_true) if legacy else (y_true, y_pred)
    cm = confusion_matrix(a, b)
    tag = "legacy_reversed" if legacy else "corrected"
    pd.DataFrame(cm).to_csv(out_dir / "confusion_matrices" / f"{scenario}_{model}_{tag}_cm.csv", index=False)


def weighted_vote(probas: Dict[str, np.ndarray], weights: Dict[str, float]) -> np.ndarray:
    # Normalize weights to avoid accidental scale differences.
    s = sum(weights.values())
    if s <= 0:
        raise ValueError(f"Invalid voting weights: {weights}")
    weights = {k: v / s for k, v in weights.items()}
    avg = None
    for name, w in weights.items():
        if name not in probas:
            raise KeyError(f"Missing probabilities for {name}")
        avg = w * probas[name] if avg is None else avg + w * probas[name]
    return avg



def limit_scenario_rows(scenario: Scenario, max_train_rows: int = 0, max_test_rows: int = 0) -> Scenario:
    if max_train_rows and scenario.X_train.shape[0] > max_train_rows:
        rng = np.random.default_rng(SEED)
        idx = rng.choice(scenario.X_train.shape[0], size=max_train_rows, replace=False)
        X_train = scenario.X_train.iloc[idx].reset_index(drop=True)
        y_train = scenario.y_train[idx]
    else:
        X_train, y_train = scenario.X_train, scenario.y_train
    if max_test_rows and scenario.X_test.shape[0] > max_test_rows:
        rng = np.random.default_rng(SEED + 1)
        idx = rng.choice(scenario.X_test.shape[0], size=max_test_rows, replace=False)
        X_test = scenario.X_test.iloc[idx].reset_index(drop=True)
        y_test = scenario.y_test[idx]
    else:
        X_test, y_test = scenario.X_test, scenario.y_test
    return Scenario(scenario.name, X_train, y_train, X_test, y_test, scenario.weights, scenario.n_estimators)


def run_scenario(
    scenario: Scenario,
    out_dir: Path,
    xgb_device: str = "cpu",
    xgb_max_depth: int = 128,
    xgb_n_estimators: int = 100,
    xgb_n_jobs: int = 1,
    save_models: bool = False,
    legacy_metrics: bool = True,
) -> Tuple[list, list]:
    print(f"\n========== {scenario.name} ==========")
    print(f"Train shape: {scenario.X_train.shape}; Test shape: {scenario.X_test.shape}; Classes: {len(np.unique(scenario.y_test))}")
    models = make_models(scenario, xgb_device=xgb_device, xgb_max_depth=xgb_max_depth, xgb_n_estimators=xgb_n_estimators, xgb_n_jobs=xgb_n_jobs)
    corrected_rows, legacy_rows = [], []
    probas: Dict[str, np.ndarray] = {}
    preds: Dict[str, np.ndarray] = {}

    for model_name, model in models.items():
        print(f"[{scenario.name}] Training {model_name}...")
        t0 = time.time()
        model.fit(scenario.X_train, scenario.y_train)
        train_time = time.time() - t0

        t1 = time.time()
        y_pred = model.predict(scenario.X_test)
        pred_time = time.time() - t1
        proba = model.predict_proba(scenario.X_test)

        preds[model_name] = y_pred
        probas[model_name] = proba

        row = {"scenario": scenario.name, "model": model_name, "train_time_sec": train_time, "predict_time_sec": pred_time}
        row.update(evaluate(scenario.y_test, y_pred, proba, legacy_reversed=False))
        corrected_rows.append(row)
        save_cm(out_dir, scenario.name, model_name, scenario.y_test, y_pred, legacy=False)

        if legacy_metrics:
            legacy = {"scenario": scenario.name, "model": model_name, "train_time_sec": train_time, "predict_time_sec": pred_time}
            legacy.update(evaluate(scenario.y_test, y_pred, proba, legacy_reversed=True))
            legacy_rows.append(legacy)
            save_cm(out_dir, scenario.name, model_name, scenario.y_test, y_pred, legacy=True)

        pd.DataFrame({"y_true": scenario.y_test, "y_pred": y_pred}).to_csv(
            out_dir / "predictions" / f"{scenario.name}_{model_name}_predictions.csv", index=False
        )

        if save_models:
            joblib.dump(model, out_dir / "trained_models" / f"{scenario.name}_{model_name}.joblib")

        print(
            f"[{scenario.name}] {model_name}: "
            f"Acc={row['accuracy']:.4f}, F1={row['f1_macro']:.4f}, AUC={row['auc_ovr_macro']:.4f}, "
            f"FPR={row['macro_fpr']:.4f}, pred_time={pred_time:.4f}s"
        )

    # Weighted voting for S3 scenarios.
    if scenario.weights:
        print(f"[{scenario.name}] Weighted voting with weights: {scenario.weights}")
        t2 = time.time()
        avg_proba = weighted_vote(probas, scenario.weights)
        y_vote = np.argmax(avg_proba, axis=1)
        vote_time = time.time() - t2

        row = {"scenario": scenario.name, "model": "PWEL_VOTING", "train_time_sec": np.nan, "predict_time_sec": vote_time}
        row.update(evaluate(scenario.y_test, y_vote, avg_proba, legacy_reversed=False))
        corrected_rows.append(row)
        save_cm(out_dir, scenario.name, "PWEL_VOTING", scenario.y_test, y_vote, legacy=False)

        if legacy_metrics:
            legacy = {"scenario": scenario.name, "model": "PWEL_VOTING", "train_time_sec": np.nan, "predict_time_sec": vote_time}
            legacy.update(evaluate(scenario.y_test, y_vote, avg_proba, legacy_reversed=True))
            legacy_rows.append(legacy)
            save_cm(out_dir, scenario.name, "PWEL_VOTING", scenario.y_test, y_vote, legacy=True)

        pd.DataFrame({"y_true": scenario.y_test, "y_pred": y_vote}).to_csv(
            out_dir / "predictions" / f"{scenario.name}_PWEL_VOTING_predictions.csv", index=False
        )
        np.save(out_dir / "predictions" / f"{scenario.name}_PWEL_VOTING_proba.npy", avg_proba)
        print(
            f"[{scenario.name}] PWEL: "
            f"Acc={row['accuracy']:.4f}, F1={row['f1_macro']:.4f}, AUC={row['auc_ovr_macro']:.4f}, "
            f"FPR={row['macro_fpr']:.4f}"
        )

    return corrected_rows, legacy_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DABEL experiments end-to-end.")
    parser.add_argument("--data_dir", type=str, default=".", help="Directory containing DABEL CSV/NPY files.")
    parser.add_argument("--out_dir", type=str, default="dabel_results", help="Output directory.")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["S1_ORIGINAL", "S2_SFS", "S3_TGAN", "S3_FDM", "S3_CFM"],
        help="Subset of scenarios to run.",
    )
    parser.add_argument("--xgb_device", type=str, default="cpu", choices=["cpu", "cuda"], help="XGBoost device.")
    parser.add_argument("--xgb_max_depth", type=int, default=128, help="XGBoost max_depth. Use 128 to reproduce notebooks; use 6-10 for a quick sanity run.")
    parser.add_argument("--xgb_n_estimators", type=int, default=100, help="XGBoost n_estimators.")
    parser.add_argument("--xgb_n_jobs", type=int, default=1, help="XGBoost CPU threads. Default 1 is safer/reproducible; increase on your machine if needed.")
    parser.add_argument(
        "--tgan_mode",
        type=str,
        default="concat_sfs",
        choices=["concat_sfs", "generated_only"],
        help="Use train_SFS + TGAN_dataset, or TGAN_dataset only.",
    )
    parser.add_argument("--save_models", action="store_true", help="Save trained models as joblib files.")
    parser.add_argument("--max_train_rows", type=int, default=0, help="Optional quick-test limit; 0 means full training set.")
    parser.add_argument("--max_test_rows", type=int, default=0, help="Optional quick-test limit; 0 means full test set.")
    parser.add_argument("--no_legacy", action="store_true", help="Do not output old reversed-order metrics.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_dirs(out_dir)

    scenarios = load_scenarios(data_dir, tgan_mode=args.tgan_mode)
    selected = [s for s in args.scenarios if s in scenarios]
    unknown = [s for s in args.scenarios if s not in scenarios]
    if unknown:
        raise ValueError(f"Unknown scenarios: {unknown}. Available: {list(scenarios)}")

    with open(out_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    all_corrected, all_legacy = [], []
    for name in selected:
        scenario_obj = limit_scenario_rows(scenarios[name], args.max_train_rows, args.max_test_rows)
        corrected, legacy = run_scenario(
            scenario_obj,
            out_dir=out_dir,
            xgb_device=args.xgb_device,
            xgb_max_depth=args.xgb_max_depth,
            xgb_n_estimators=args.xgb_n_estimators,
            xgb_n_jobs=args.xgb_n_jobs,
            save_models=args.save_models,
            legacy_metrics=not args.no_legacy,
        )
        all_corrected.extend(corrected)
        all_legacy.extend(legacy)
        pd.DataFrame(all_corrected).to_csv(out_dir / "results_corrected.csv", index=False)
        if all_legacy:
            pd.DataFrame(all_legacy).to_csv(out_dir / "results_legacy_reversed.csv", index=False)

    print("\nDone.")
    print(f"Corrected metrics: {out_dir / 'results_corrected.csv'}")
    if all_legacy:
        print(f"Legacy reversed metrics: {out_dir / 'results_legacy_reversed.csv'}")


if __name__ == "__main__":
    main()
