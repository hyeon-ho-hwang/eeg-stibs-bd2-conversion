#!/usr/bin/env python3
"""Dataset-agnostic nested cross-validation pipeline for tabular EEG features.

Implements leakage-controlled repeated nested cross-validation (supporting both
subject-level and group-aware repeated-measure tables) with embedded preprocessing,
feature selection, class-imbalance resampling, hyperparameter optimization,
out-of-fold bootstrap confidence intervals, full-retraining permutation inference,
and optional SHAP feature attribution.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import tempfile
import warnings
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from pathlib import Path
from itertools import product
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# Configure a writable Matplotlib cache directory prior to importing matplotlib.
if "MPLCONFIGDIR" not in os.environ:
    uid = str(os.getuid()) if hasattr(os, "getuid") else "na"
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), f"mplconfig_generic_eeg_{uid}")
try:
    os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
except Exception:
    os.environ["MPLCONFIGDIR"] = tempfile.mkdtemp(prefix="mplconfig_generic_eeg_")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from imblearn.over_sampling import RandomOverSampler, SMOTE, BorderlineSMOTE, SVMSMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif, mutual_info_classif, RFE
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    ParameterSampler,
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis

try:
    from imblearn.ensemble import BalancedRandomForestClassifier
    HAS_BRF = True
except Exception:
    BalancedRandomForestClassifier = None
    HAS_BRF = False

try:
    from sklearn.model_selection import StratifiedGroupKFold
    HAS_SGKF = True
except Exception:
    StratifiedGroupKFold = None
    HAS_SGKF = False

try:
    from scipy.stats import loguniform, t as student_t, ttest_rel, ttest_1samp, wilcoxon
    HAS_LOGUNIFORM = True
    HAS_STUDENT_T = True
    HAS_SCIPY_STATS = True
except Exception:
    loguniform = None
    student_t = None
    ttest_rel = None
    ttest_1samp = None
    wilcoxon = None
    HAS_LOGUNIFORM = False
    HAS_STUDENT_T = False
    HAS_SCIPY_STATS = False

try:
    import shap
    HAS_SHAP = True
except Exception:
    shap = None
    HAS_SHAP = False

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    XGBClassifier = None
    HAS_XGB = False


_HAS_BRF = HAS_BRF
_HAS_SGKF = HAS_SGKF
_HAS_LOGUNIFORM = HAS_LOGUNIFORM
_HAS_STUDENT_T = HAS_STUDENT_T
_HAS_SHAP = HAS_SHAP
_HAS_XGB = HAS_XGB


COMMON_ID_CANDIDATES = ("id", "subject_id", "participant_id", "patient_id")
COMMON_LABEL_CANDIDATES = ("label", "group", "target", "class", "y")
DEFAULT_MODELS = ("logreg", "svm_rbf", "random_forest", "gradient_boosting")

MODEL_ALIASES = {
    "logreg": "LogReg_L1L2",
    "logistic_regression": "LogReg_L1L2",
    "logreg_l1l2": "LogReg_L1L2",
    "svm_rbf": "SVM_RBF",
    "svm": "SVM_RBF",
    "svm_linearsvc": "SVM_LinearSVC",
    "linear_svc": "SVM_LinearSVC",
    "ridge_classifier": "RidgeClassifier",
    "ridge": "RidgeClassifier",
    "lda": "LDA",
    "lda_shrinkage": "LDA_Shrinkage",
    "qda": "QDA",
    "random_forest": "RandomForest",
    "rf": "RandomForest",
    "balanced_random_forest": "BalancedRandomForest",
    "brf": "BalancedRandomForest",
    "gradient_boosting": "GradientBoosting",
    "gb": "GradientBoosting",
    "mlp": "MLP",
    "xgboost": "XGBoost",
}
CANONICAL_MODELS = {
    "LogReg_L1L2",
    "SVM_RBF",
    "SVM_LinearSVC",
    "RidgeClassifier",
    "LDA",
    "LDA_Shrinkage",
    "QDA",
    "RandomForest",
    "BalancedRandomForest",
    "GradientBoosting",
    "MLP",
    "XGBoost",
}
STUDY_MODELS = (
    "LogReg_L1L2", "SVM_RBF", "SVM_LinearSVC", "RidgeClassifier", "LDA", "LDA_Shrinkage",
    "RandomForest", "BalancedRandomForest", "GradientBoosting", "MLP", "XGBoost",
)
STUDY_SAMPLERS = ("passthrough", "over", "smote", "borderline_smote", "svmsmote", "adasyn")
SELECTOR_KEYS = ["passthrough", "var", "corr", "kbest_f", "kbest_mi", "rfe"]
SAMPLER_KEYS = ["passthrough", "over", "under", "smote", "borderline_smote", "svmsmote", "adasyn"]

_DEFAULT_K_LIST = [5, 10, 15, 20, "all"]
_DEFAULT_CORR_LIST = [0.90, 0.93, 0.95, 0.97]
_DEFAULT_VAR_LIST = [0.0, 1e-6, 1e-5, 1e-4]
_SELECTOR_KEYS = SELECTOR_KEYS
_SAMPLER_KEYS = SAMPLER_KEYS


@dataclass(frozen=True)
class DataConfig:
    input_path: str
    sheet_name: Optional[str] = None
    id_col: Optional[str] = None
    label_col: Optional[str] = None
    group_col: Optional[str] = None
    include_regex: Optional[str] = None
    exclude_regex: Optional[str] = None
    positive_labels: Optional[Tuple[str, ...]] = None
    negative_labels: Optional[Tuple[str, ...]] = None
    repeated_measure_strategy: str = "none"
    protected_features: Tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class CVConfig:
    outer_splits: int = 5
    outer_repeats: int = 1
    inner_splits: int = 3
    seed: int = 42


@dataclass(frozen=True)
class SearchConfig:
    method: str = "random"
    n_iter: int = 30
    scoring: str = "roc_auc"
    threshold_mode: str = "youden"
    n_jobs: int = -1
    random_state: int = 42
    error_score: float = np.nan
    metric_level: str = "auto"
    group_score_agg: str = "mean"


@dataclass(frozen=True)
class OutputConfig:
    output_dir: str = "outputs"
    save_fold_metrics: bool = True
    save_oof_predictions: bool = True
    save_feature_frequencies: bool = True
    fig_formats: Tuple[str, ...] = ("tiff",)
    fig_dpi: int = 600
    fig_font_family: str = "Times New Roman"
    fig_font_size: int = 10


@dataclass(frozen=True)
class PipelineConfig:
    data: DataConfig
    cv: CVConfig = CVConfig()
    search: SearchConfig = SearchConfig()
    output: OutputConfig = OutputConfig()
    models: Tuple[str, ...] = DEFAULT_MODELS
    seeds: Tuple[int, ...] = field(default_factory=tuple)
    n_boot: int = 2000
    run_permutation: bool = False
    n_permutations: int = 200
    perm_stats: Tuple[str, ...] = ("pooled_auc", "balanced_accuracy", "accuracy")
    enable_xgboost: bool = False
    run_shap: bool = False
    run_xai_fallback: bool = False
    selector: str = "auto"
    sampler: str = "auto"
    auto_test_combinations: bool = False
    combo_models: Tuple[str, ...] = field(default_factory=tuple)
    combo_selectors: Tuple[str, ...] = field(default_factory=tuple)
    combo_samplers: Tuple[str, ...] = field(default_factory=tuple)
    run_ablation: bool = False
    ablation_sets: Tuple[str, ...] = field(default_factory=tuple)
    verbose: int = 1


def ensure_dir(path: str | Path) -> Path:
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def to_jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return {key: to_jsonable(val) for key, val in asdict(value).items()}
    if isinstance(value, dict):
        return {str(key): to_jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, (np.floating, np.integer)):
        return to_jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


json_sanitize = to_jsonable


def save_json(data: Any, path: str | Path) -> None:
    path_obj = Path(path)
    ensure_dir(path_obj.parent)
    with path_obj.open("w", encoding="utf-8") as handle:
        json.dump(to_jsonable(data), handle, indent=2, ensure_ascii=False, allow_nan=False)


def save_dataframe(df: pd.DataFrame, path: str | Path, index: bool = False) -> None:
    path_obj = Path(path)
    ensure_dir(path_obj.parent)
    _excel_safe(df).to_excel(path_obj, index=index)


save_dataframe_xlsx = save_dataframe


def save_dataframe_outputs(df: pd.DataFrame, out_dir: str | Path, stem: str, index: bool = False) -> None:
    out_dir = ensure_dir(out_dir)
    save_dataframe(df, Path(out_dir) / f"{stem}.xlsx", index=index)


def set_global_seed(seed: int) -> None:
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def _excel_safe(frame):
    def escape(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value
    result = frame.copy()
    for column in result.select_dtypes(include=["object", "string"]).columns:
        result[column] = result[column].map(escape)
    result.columns = result.columns.map(escape)
    return result


def _read_local_table(path, sheet=None):
    """Reject ambiguous headers before pandas can rename repeated columns."""
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise ValueError("A local CSV or Excel file is required.")
    if path.lower().endswith((".xlsx", ".xls")):
        reader = pd.read_excel
        opts = {"sheet_name": sheet if sheet is not None else 0}
    elif path.lower().endswith(".csv"):
        reader = pd.read_csv
        opts = {}
    else:
        raise ValueError("Supported formats are CSV, XLSX and XLS.")
    header = reader(path, **opts, header=None, nrows=1, keep_default_na=False).iloc[0]
    names = [str(value).strip() for value in header]
    if (any(not name or name.startswith(("=", "+", "-", "@")) for name in names)
            or len({name.casefold() for name in names}) != len(names)):
        raise ValueError("Use unique, nonempty plain-text column names.")
    frame = reader(path, **opts, dtype=object)
    if frame.empty or frame.shape[1] != len(names) or not isinstance(frame.index, pd.RangeIndex):
        raise ValueError("Empty table or inconsistent column count.")
    frame.columns = names
    return frame


def _validate_features(frame, names):
    metadata = {"id", "group", "label", "target", "class", "subject", "subjectid",
                "participantid", "patientid", "diagnosis", "outcome", "filename",
                "recordid", "sessionid", "segmentid", "index", "patient", "name", "email"}
    for name in names:
        key = "".join(c for c in str(name).casefold() if c.isalnum())
        if key in metadata or key.startswith("unnamed"):
            raise ValueError("Possible identifier or outcome in features. Select predictors explicitly.")
    numeric = frame[names].apply(pd.to_numeric, errors="raise")
    values = numeric.to_numpy(dtype=float, na_value=np.nan)
    if not names or np.isinf(values).any() or np.isnan(values).all(axis=0).any():
        raise ValueError("Predictors must be numeric with no infinite or entirely missing columns.")
    return numeric


def _check_identifiers(frame, id_col, group_col, label_col):
    if not group_col or label_col in (group_col, id_col):
        raise ValueError("Specify a participant key distinct from the outcome.")
    for key in {id_col, group_col} - {None}:
        if frame[key].isna().any():
            raise ValueError("Missing participant or group key.")
        frame[key] = frame[key].astype(str).str.strip()
        if frame[key].str.casefold().nunique() != frame[key].nunique():
            raise ValueError("Participant codes must not differ only by letter case.")
        if frame[key].eq("").any():
            raise ValueError("Empty participant or group key.")
    if id_col and (frame.groupby(id_col)[group_col].nunique() != 1).any():
        raise ValueError("A participant belongs to multiple cross-validation groups.")
    if frame[label_col].isna().any() or (frame.groupby(group_col)[label_col].nunique() != 1).any():
        raise ValueError("Missing or inconsistent outcome within a group.")
    # Use sequential run-local codes in exported split manifests and predictions.
    for key in {id_col, group_col} - {None}:
        codes, _ = pd.factorize(frame[key], sort=False)
        frame[key] = [f"unit_{code + 1}" for code in codes]


def read_table(path: str, sheet_name: Optional[str] = None) -> pd.DataFrame:
    return _read_local_table(path, sheet_name)


def _normalize_token(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value).strip().lower()


def _canonicalize_column_token(value: Any) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip()).casefold()


def normalize_model_name(name: str) -> str:
    raw = str(name).strip()
    if raw in CANONICAL_MODELS:
        return raw
    lowered = raw.lower()
    if lowered in MODEL_ALIASES:
        return MODEL_ALIASES[lowered]
    raise ValueError(
        f"Unknown model name: {name}. Available canonical names are: {sorted(CANONICAL_MODELS)}. "
        f"Accepted aliases include: {sorted(set(DEFAULT_MODELS))}"
    )


def normalize_model_list(names: Sequence[str]) -> Tuple[str, ...]:
    normalized = [normalize_model_name(name) for name in names]
    seen = set()
    ordered = []
    for name in normalized:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return tuple(ordered)


def infer_class_display_names(label_mapping: Mapping[str, Any]) -> List[str]:
    mode = str(label_mapping.get("mode", "")).lower().strip()
    if mode == "automatic":
        return [f"0 ({label_mapping.get('negative_label', 'negative')})", f"1 ({label_mapping.get('positive_label', 'positive')})"]
    neg = label_mapping.get("negative_labels", ["negative"])
    pos = label_mapping.get("positive_labels", ["positive"])
    neg_txt = ",".join([str(x) for x in neg]) if isinstance(neg, (list, tuple)) else str(neg)
    pos_txt = ",".join([str(x) for x in pos]) if isinstance(pos, (list, tuple)) else str(pos)
    return [f"0 ({neg_txt})", f"1 ({pos_txt})"]


@dataclass(frozen=True)
class FigConfig:
    formats: Tuple[str, ...] = ("tiff",)
    dpi: int = 600
    font_family: str = "Times New Roman"
    font_size: int = 10
    transparent: bool = False


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop features with abs(corr)>threshold using a deterministic greedy rule.

    The first surviving column in the current input order is retained, so the
    result is reproducible for a fixed column order but not order-invariant.
    """
    def __init__(self, threshold: float = 0.95, method: str = "pearson"):
        self.threshold = float(threshold)
        self.method = str(method)
        self.support_mask_: Optional[np.ndarray] = None

    def fit(self, X, y=None):
        X = np.asarray(X)
        n = X.shape[1]
        if n <= 1:
            self.support_mask_ = np.ones(n, dtype=bool)
            return self
        df = pd.DataFrame(X)
        corr = df.corr(method=self.method).values
        corr = np.nan_to_num(corr, nan=0.0)
        keep = np.ones(n, dtype=bool)
        for i in range(n):
            if not keep[i]:
                continue
            for j in range(i + 1, n):
                if keep[j] and abs(corr[i, j]) > self.threshold:
                    keep[j] = False
        self.support_mask_ = keep
        return self

    def transform(self, X):
        if self.support_mask_ is None:
            raise RuntimeError("CorrelationFilter not fit")
        X = np.asarray(X)
        return X[:, self.support_mask_]

    def get_support(self, indices: bool = False):
        if self.support_mask_ is None:
            raise RuntimeError("CorrelationFilter not fit")
        if indices:
            return np.where(self.support_mask_)[0]
        return self.support_mask_


class CovariateProtector(BaseEstimator, TransformerMixin):
    """Ensure protected feature indices are always retained (e.g., BDI in EEG+BDI)."""
    def __init__(self, base_selector: Any, protected_indices: Optional[List[int]] = None):
        self.base_selector = base_selector
        self.protected_indices = protected_indices
        self.support_mask_: Optional[np.ndarray] = None

    def fit(self, X, y=None):
        X = np.asarray(X)
        n = X.shape[1]
        bs = clone(self.base_selector)
        bs.fit(X, y)
        self.base_selector_ = bs

        if not hasattr(bs, "get_support"):
            warnings.warn(
                "CovariateProtector received a base_selector without get_support(); "
                "falling back to passthrough selection to avoid dropping protected features.",
                stacklevel=2,
            )
            self.support_mask_ = np.ones(n, dtype=bool)
            return self

        base_mask = np.asarray(bs.get_support(), dtype=bool)
        if base_mask.shape[0] != n:
            raise ValueError("Base selector support length mismatch")

        prot = np.zeros(n, dtype=bool)
        for idx in self.protected_indices or []:
            if not 0 <= int(idx) < n:
                raise ValueError("Invalid protected feature index.")
            prot[int(idx)] = True
        self.support_mask_ = np.logical_or(base_mask, prot)
        return self

    def transform(self, X):
        if self.support_mask_ is None:
            raise RuntimeError("CovariateProtector not fit")
        X = np.asarray(X)
        return X[:, self.support_mask_]

    def get_support(self, indices: bool = False):
        if self.support_mask_ is None:
            raise RuntimeError("CovariateProtector not fit")
        if indices:
            return np.where(self.support_mask_)[0]
        return self.support_mask_


ProtectedSelector = CovariateProtector


def resolve_column(
    df: pd.DataFrame,
    spec: Optional[str],
    *,
    candidates: Sequence[str] = (),
    required: bool = True,
) -> Optional[str]:
    """Resolve a column by index, exact name, or candidate-name inference."""

    columns = [str(col) for col in df.columns]
    canonical_map: Dict[str, List[str]] = {}
    for col in columns:
        canonical_map.setdefault(_canonicalize_column_token(col), []).append(col)

    def _resolve_by_name(name: str, *, source: str) -> str:
        exact_matches = [col for col in columns if col == name]
        if len(exact_matches) == 1:
            return exact_matches[0]
        if len(exact_matches) > 1:
            raise ValueError(
                f"Ambiguous {source}: {name!r} matches duplicate columns {exact_matches}."
            )

        canonical = _canonicalize_column_token(name)
        matches = canonical_map.get(canonical, [])
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous {source}: {name!r} matches multiple columns {matches}. "
                "Please pass a zero-based column index instead."
            )
        raise ValueError(f"Column not found: {name}. Available columns are: {columns}")

    if spec is not None and str(spec).strip() != "":
        raw_spec = str(spec)
        stripped_spec = raw_spec.strip()
        if stripped_spec.isdigit():
            index = int(stripped_spec)
            if not 0 <= index < len(columns):
                raise ValueError(f"Column index out of range: {index}")
            chosen = columns[index]
            if columns.count(chosen) > 1:
                dup_positions = [i for i, col in enumerate(columns) if col == chosen]
                raise ValueError(
                    f"Column index {index} resolves to duplicated label {chosen!r} at positions {dup_positions}. "
                    "Please rename duplicate columns or load the table through read_table() so exact duplicates are deduplicated first."
                )
            return chosen
        try:
            return _resolve_by_name(raw_spec, source="column specification")
        except ValueError:
            if raw_spec != stripped_spec and stripped_spec != "":
                return _resolve_by_name(stripped_spec, source="column specification")
            raise

    for candidate in candidates:
        canonical = _canonicalize_column_token(candidate)
        matches = canonical_map.get(canonical, [])
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous inferred column for candidate {candidate!r}: matches {matches}. "
                "Please specify the column explicitly."
            )

    if required:
        raise ValueError(
            f"Unable to infer the required column. Available columns are: {columns}"
        )
    return None


def map_binary_labels(
    series: pd.Series,
    positive_labels: Optional[Sequence[str]] = None,
    negative_labels: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Map arbitrary labels onto a binary 0/1 encoding."""

    if series.isna().any():
        raise ValueError("The label column contains missing values.")

    raw_values = series.to_numpy()
    normalized = np.array([_normalize_token(value) for value in raw_values], dtype=object)

    if any(token == "" for token in normalized):
        raise ValueError("Blank label encountered.")
    if positive_labels or negative_labels:
        positive_set = {_normalize_token(value) for value in (positive_labels or [])}
        negative_set = {_normalize_token(value) for value in (negative_labels or [])}

        unique_tokens = {_normalize_token(value) for value in pd.unique(raw_values)}
        if not positive_set:
            raise ValueError("positive_labels must be provided when manual label mapping is used.")
        if not negative_set:
            if len(unique_tokens) != 2:
                raise ValueError("Explicit negative labels are required for more than two categories.")
            negative_set = unique_tokens - positive_set

        if positive_set & negative_set:
            raise ValueError("positive_labels and negative_labels overlap after normalization.")

        unknown = unique_tokens - positive_set - negative_set
        if unknown:
            raise ValueError(f"Unmapped label values detected: {sorted(unknown)}")

        y = np.array([1 if token in positive_set else 0 for token in normalized], dtype=int)
        mapped_classes = np.unique(y)
        if mapped_classes.size != 2:
            raise ValueError(
                "Manual label mapping requires both binary classes to be present after mapping. "
                f"Found mapped classes {mapped_classes.tolist()} for labels {sorted(unique_tokens)}"
            )
        mapping = {
            "negative_labels": sorted(negative_set),
            "positive_labels": sorted(positive_set),
            "mode": "manual",
        }
        return y, mapping

    unique_values = list(pd.unique(raw_values))
    if len(unique_values) != 2:
        raise ValueError(
            "Automatic label mapping requires exactly two distinct labels. "
            f"Found {len(unique_values)} unique values: {unique_values}"
        )

    numeric_unique = pd.to_numeric(pd.Series(unique_values), errors="coerce")
    if numeric_unique.notna().all():
        order = [unique_values[index] for index in np.argsort(numeric_unique.to_numpy())]
    else:
        order = sorted(unique_values, key=lambda value: str(value))

    negative_value, positive_value = order[0], order[1]
    negative_token = _normalize_token(negative_value)
    positive_token = _normalize_token(positive_value)
    if negative_token == positive_token or not negative_token or not positive_token:
        raise ValueError("Both class labels must remain distinct and nonempty after normalization.")
    y = np.array([0 if token == negative_token else 1 for token in normalized], dtype=int)

    mapping = {
        "negative_label": negative_value,
        "positive_label": positive_value,
        "mode": "automatic",
    }
    return y, mapping


def select_feature_columns(
    df: pd.DataFrame,
    *,
    id_col: Optional[str],
    label_col: str,
    group_col: Optional[str],
    include_regex: Optional[str],
    exclude_regex: Optional[str],
    protected_features: Sequence[str],
) -> Tuple[List[str], List[int]]:
    """Select numeric feature columns and resolve protected feature indices."""

    excluded = {value for value in [id_col, label_col, group_col] if value is not None}
    numeric_columns = [
        str(column)
        for column in df.columns
        if str(column) not in excluded
    ]

    if include_regex:
        include_pattern = re.compile(include_regex)
        numeric_columns = [column for column in numeric_columns if include_pattern.search(column)]
    if exclude_regex:
        exclude_pattern = re.compile(exclude_regex)
        numeric_columns = [column for column in numeric_columns if not exclude_pattern.search(column)]

    if not numeric_columns:
        raise ValueError("No predictor columns were selected.")

    protected_indices: List[int] = []
    for feature_name in protected_features:
        if feature_name not in numeric_columns:
            raise ValueError(
                f"Protected feature '{feature_name}' is not present in the selected feature set."
            )
        protected_indices.append(numeric_columns.index(feature_name))

    return numeric_columns, protected_indices


def _check_group_label_consistency(df: pd.DataFrame, group_col: str, label_col: str) -> None:
    """Verify that all rows within a group share the same label."""

    grouped = df.groupby(group_col, sort=False)[label_col].nunique()
    bad_groups = grouped[grouped > 1]
    if not bad_groups.empty:
        raise ValueError(
            "Inconsistent labels were found within repeated-measure groups. "
            f"Example groups: {bad_groups.index.astype(str).tolist()[:5]}"
        )


def _check_group_column_consistency(
    df: pd.DataFrame,
    group_col: str,
    columns: Sequence[str],
) -> None:
    """Verify that keep-first columns are constant within each group."""

    issues: List[str] = []
    for column in columns:
        grouped = df.groupby(group_col, sort=False)[column].nunique(dropna=False)
        bad_groups = grouped[grouped > 1]
        if not bad_groups.empty:
            issues.append(f"{column}: {bad_groups.index.astype(str).tolist()[:5]}")

    if issues:
        raise ValueError(
            "Inconsistent non-numeric values were found within repeated-measure groups for columns "
            f"that would otherwise use keep_first. Examples -> {'; '.join(issues[:5])}"
        )


def apply_repeated_measure_strategy(
    df: pd.DataFrame,
    *,
    group_col: Optional[str],
    label_col: str,
    id_col: Optional[str],
    strategy: str,
    random_state: int,
) -> pd.DataFrame:
    """Apply a generic repeated-measure handling strategy."""

    strategy = str(strategy).lower().strip()
    if strategy not in {"none", "aggregate_mean", "aggregate_median", "random_one"}:
        raise ValueError(
            "repeated_measure_strategy must be one of: none, aggregate_mean, "
            "aggregate_median, random_one."
        )

    if group_col is None or group_col not in df.columns:
        if strategy != "none":
            raise ValueError(
                "repeated_measure_strategy requires a valid group column when the strategy is not 'none'."
            )
        return df.copy()

    if df[group_col].isna().any():
        raise ValueError(f"Missing values detected in group/ID column '{group_col}'.")
    group_series = df[group_col].astype(str)
    has_repeated_groups = bool(group_series.duplicated().any())
    if has_repeated_groups:
        _check_group_label_consistency(df, group_col, label_col)

    if not has_repeated_groups or strategy == "none":
        return df.copy()

    if strategy == "random_one":
        rng = np.random.default_rng(int(random_state))
        picked_indices: List[int] = []
        for _, group_df in df.groupby(group_col, sort=False):
            picked_indices.append(int(rng.choice(group_df.index.to_numpy())))
        return df.loc[picked_indices].reset_index(drop=True)

    numeric_excluded = {value for value in [label_col, group_col, id_col] if value is not None}
    numeric_columns = [
        str(column)
        for column in df.columns
        if pd.api.types.is_numeric_dtype(df[column]) and str(column) not in numeric_excluded
    ]
    keep_first = [str(column) for column in df.columns if str(column) not in numeric_columns and str(column) != label_col]
    keep_first = list(dict.fromkeys(keep_first))
    keep_first_non_group = [column for column in keep_first if column not in {group_col, id_col}]
    _check_group_column_consistency(df, group_col, keep_first_non_group)

    aggregated_rows: List[Dict[str, Any]] = []
    for group_id, group_df in df.groupby(group_col, sort=False):
        row: Dict[str, Any] = {group_col: group_id}
        row[label_col] = group_df[label_col].iloc[0]
        for column in keep_first:
            if column == group_col:
                continue
            if id_col is not None and column == id_col:
                id_values = group_df[column]
                if id_values.nunique(dropna=False) == 1:
                    row[column] = id_values.iloc[0]
                else:
                    row[column] = group_id
                continue
            row[column] = group_df[column].iloc[0]
        for column in numeric_columns:
            values = pd.to_numeric(group_df[column], errors="coerce").to_numpy(dtype=float)
            if strategy == "aggregate_mean":
                row[column] = float(np.nanmean(values))
            else:
                row[column] = float(np.nanmedian(values))
        aggregated_rows.append(row)

    aggregated_df = pd.DataFrame(aggregated_rows)
    if id_col and id_col not in aggregated_df.columns and id_col in df.columns:
        aggregated_df[id_col] = aggregated_df[group_col]
    ordered_columns = [column for column in df.columns if column in aggregated_df.columns]
    remainder_columns = [column for column in aggregated_df.columns if column not in ordered_columns]
    return aggregated_df[ordered_columns + remainder_columns].reset_index(drop=True)


def env_versions() -> Dict[str, str]:
    import sklearn
    import imblearn
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "imblearn": imblearn.__version__,
        "matplotlib": matplotlib.__version__,
        "scipy": (__import__("scipy").__version__ if _HAS_LOGUNIFORM else "not_installed"),
        "xgboost": (getattr(__import__("xgboost"), "__version__", "NA") if _HAS_XGB else "not_installed"),
        "balanced_random_forest": ("available" if _HAS_BRF else "not_installed"),
        "shap": (getattr(__import__("shap"), "__version__", "NA") if _HAS_SHAP else "not_installed"),
    }


def configure_matplotlib(fig_cfg: FigConfig) -> None:
    try:
        matplotlib.set_loglevel("error")
    except Exception:
        pass
    try:
        import logging
        logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    except Exception:
        pass

    matplotlib.rcParams.update(
        {
            "font.family": fig_cfg.font_family,
            "font.size": fig_cfg.font_size,
            "axes.labelsize": fig_cfg.font_size,
            "axes.titlesize": fig_cfg.font_size,
            "legend.fontsize": max(8, fig_cfg.font_size - 2),
            "xtick.labelsize": max(8, fig_cfg.font_size - 2),
            "ytick.labelsize": max(8, fig_cfg.font_size - 2),
        }
    )

    try:
        from matplotlib import font_manager
        names = {f.name for f in font_manager.fontManager.ttflist}
        if fig_cfg.font_family not in names:
            warnings.warn(
                f"[Figure] Font '{fig_cfg.font_family}' not installed. Matplotlib will fall back to an available font."
            )
    except Exception:
        pass


def _normalize_fig_formats(fmt_str: str) -> Tuple[str, ...]:
    fmts = []
    for x in str(fmt_str).split(","):
        x = x.strip().lower()
        if not x:
            continue
        if x.startswith("."):
            x = x[1:]
        fmts.append(x)
    return tuple(fmts) if fmts else ("tiff",)


def save_figure(fig: plt.Figure, base_path_no_ext: str, fig_cfg: FigConfig) -> None:
    out_dir = os.path.dirname(base_path_no_ext)
    if out_dir:
        ensure_dir(out_dir)
    for fmt in fig_cfg.formats:
        path = f"{base_path_no_ext}.{fmt}"
        fig.savefig(path, dpi=fig_cfg.dpi, bbox_inches="tight", transparent=fig_cfg.transparent)


def plot_roc(y_true: np.ndarray, y_score: np.ndarray, title: str) -> plt.Figure:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    fig, ax = plt.subplots(figsize=(4.0, 4.0))
    try:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auc = roc_auc_score(y_true, y_score)
        ax.plot(fpr, tpr, label=f"AUC={auc:.3f}")
    except Exception as e:
        ax.text(0.5, 0.5, f"ROC unavailable: {e}", ha="center", va="center")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    return fig


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str], title: str) -> plt.Figure:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.0, 3.5))
    im = ax.imshow(cm, interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(2),
        yticks=np.arange(2),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True",
        xlabel="Predicted",
        title=title,
    )
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    return fig


def export_confusion_outputs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str],
    out_dir: str,
    model_name: str,
    fig_cfg: FigConfig,
) -> None:
    ensure_dir(out_dir)
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    save_dataframe_xlsx(cm_df, os.path.join(out_dir, f"confusion_{model_name}.xlsx"), index=True)

    with np.errstate(divide="ignore", invalid="ignore"):
        cmn = cm / cm.sum(axis=1, keepdims=True)
    cmn = np.nan_to_num(cmn, nan=0.0)
    cmn_df = pd.DataFrame(cmn, index=labels, columns=labels)
    save_dataframe_xlsx(cmn_df, os.path.join(out_dir, f"confusion_{model_name}_normalized.xlsx"), index=True)

    fig = save_confusion_matrix(y_true, y_pred, labels=labels, title=f"{model_name} Confusion")
    save_figure(fig, os.path.join(out_dir, f"confusion_{model_name}"), fig_cfg)
    plt.close(fig)


def _logspace_list(lo: float, hi: float, n: int) -> List[float]:
    lo = float(lo); hi = float(hi); n = int(n)
    if n <= 1:
        return [lo]
    return [float(x) for x in np.logspace(math.log10(lo), math.log10(hi), n)]


def build_candidate_models(seed: int, enable_xgboost: bool, search_method: str) -> Dict[str, Tuple[Any, Any]]:
    seed = int(seed)
    sm = str(search_method).lower().strip()
    continuous = (sm != "grid") and _HAS_LOGUNIFORM

    models: Dict[str, Tuple[Any, Any]] = {}

    models["SVM_RBF"] = (
        SVC(kernel="rbf", probability=False, class_weight="balanced", random_state=seed),
        {
            "clf__C": (loguniform(1e-3, 1e3) if continuous else _logspace_list(1e-3, 1e3, 13)),
            "clf__gamma": (loguniform(1e-4, 1e1) if continuous else list(np.unique(np.concatenate([np.logspace(-4, 0, 13), np.logspace(0, 1, 4)])))),
        },
    )

    models["SVM_LinearSVC"] = (
        LinearSVC(class_weight="balanced", random_state=seed, max_iter=20000),
        {"clf__C": (loguniform(1e-4, 1e2) if continuous else _logspace_list(1e-4, 1e2, 12))},
    )

    models["LogReg_L1L2"] = (
        LogisticRegression(
            class_weight="balanced",
            solver="saga",
            max_iter=20000,
            random_state=seed,
        ),
        {
            "clf__l1_ratio": [1.0, 0.0],
            "clf__C": (loguniform(1e-4, 1e3) if continuous else _logspace_list(1e-4, 1e3, 14)),
        },
    )

    models["RidgeClassifier"] = (
        RidgeClassifier(class_weight="balanced", random_state=seed),
        {
            "clf__alpha": (loguniform(1e-3, 1e3) if continuous else _logspace_list(1e-3, 1e3, 13)),
            "clf__solver": ["auto", "svd", "lsqr", "sag", "saga"],
        },
    )

    models["LDA"] = (LinearDiscriminantAnalysis(), {})

    models["LDA_Shrinkage"] = (
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        {},
    )

    models["QDA"] = (QuadraticDiscriminantAnalysis(), {"clf__reg_param": np.linspace(0.0, 0.5, 6).tolist()})

    models["RandomForest"] = (
        RandomForestClassifier(
            n_estimators=500, class_weight="balanced", random_state=seed, n_jobs=1
        ),
        {
            "clf__n_estimators": [200, 500, 800],
            "clf__max_depth": [None, 3, 5, 10],
            "clf__min_samples_leaf": [1, 2, 4],
            "clf__max_features": ["sqrt", "log2", None],
        },
    )

    if _HAS_BRF:
        models["BalancedRandomForest"] = (
            BalancedRandomForestClassifier(
                n_estimators=500,
                random_state=seed,
                n_jobs=1,
            ),
            {
                "clf__n_estimators": [200, 500, 800],
                "clf__max_depth": [None, 3, 5, 10],
                "clf__min_samples_leaf": [1, 2, 4],
                "clf__max_features": ["sqrt", "log2", None],
            },
        )

    models["GradientBoosting"] = (
        GradientBoostingClassifier(random_state=seed),
        {
            "clf__n_estimators": [100, 300, 500],
            "clf__learning_rate": [0.01, 0.05, 0.1],
            "clf__max_depth": [1, 2, 3],
            "clf__subsample": [0.7, 0.9, 1.0],
        },
    )

    models["MLP"] = (
        MLPClassifier(
            random_state=seed,
            max_iter=4000,
            early_stopping=False,
            n_iter_no_change=30,
        ),
        {
            "clf__hidden_layer_sizes": [(20,), (50,), (50, 20)],
            "clf__alpha": (_logspace_list(1e-5, 1e-1, 7)),
            "clf__learning_rate_init": (_logspace_list(1e-4, 1e-2, 6)),
        },
    )

    if enable_xgboost and _HAS_XGB:
        models["XGBoost"] = (
            XGBClassifier(
                random_state=seed,
                n_estimators=400,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=1.0,
                eval_metric="logloss",
                n_jobs=1,
                verbosity=0,
            ),
            {
                "clf__scale_pos_weight": [1.0, 2.0, 4.0, 8.0],
                "clf__n_estimators": [200, 400, 600],
                "clf__max_depth": [2, 3, 4],
                "clf__learning_rate": [0.01, 0.05, 0.1],
                "clf__subsample": [0.7, 0.9, 1.0],
                "clf__colsample_bytree": [0.7, 0.9, 1.0],
                "clf__reg_lambda": [0.0, 1.0, 5.0, 10.0],
            },
        )

    return models


def _safe_k_list(n_features: int) -> List[Any]:
    n_features = int(n_features)
    if n_features <= 0:
        return ["all"]
    out: List[Any] = []
    for k in _DEFAULT_K_LIST:
        if k == "all":
            out.append("all")
        else:
            if int(k) <= n_features:
                out.append(int(k))
    return out if out else ["all"]


def _safe_rfe_n_list(n_features: int) -> List[int]:
    n_features = int(n_features)
    base = [5, 10, 15, 20]
    out = [n for n in base if n <= n_features]
    if not out:
        out = [max(1, min(n_features, 5))]
    return out


def build_selector_spaces(seed: int, n_features: int, protected_indices: Optional[List[int]]) -> List[Dict[str, Any]]:
    from functools import partial
    seed = int(seed)
    prot = list(protected_indices) if protected_indices else None
    k_list = _safe_k_list(n_features)
    rfe_n_list = _safe_rfe_n_list(n_features)

    mi = partial(mutual_info_classif, random_state=seed)

    base_lr = SkPipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            solver="liblinear",
            class_weight="balanced",
            random_state=seed,
            max_iter=5000,
        )),
    ])

    spaces: List[Dict[str, Any]] = [{"selector": ["passthrough"]}]

    var_sel: Any = VarianceThreshold()
    if prot is not None:
        var_sel = CovariateProtector(var_sel, prot)
        spaces.append({"selector": [var_sel], "selector__base_selector__threshold": _DEFAULT_VAR_LIST})
    else:
        spaces.append({"selector": [var_sel], "selector__threshold": _DEFAULT_VAR_LIST})

    corr_sel: Any = CorrelationFilter()
    if prot is not None:
        corr_sel = CovariateProtector(corr_sel, prot)
        spaces.append({"selector": [corr_sel], "selector__base_selector__threshold": _DEFAULT_CORR_LIST})
    else:
        spaces.append({"selector": [corr_sel], "selector__threshold": _DEFAULT_CORR_LIST})

    skb_f: Any = SelectKBest(score_func=f_classif)
    if prot is not None:
        skb_f = CovariateProtector(skb_f, prot)
        spaces.append({"selector": [skb_f], "selector__base_selector__k": k_list})
    else:
        spaces.append({"selector": [skb_f], "selector__k": k_list})

    skb_mi: Any = SelectKBest(score_func=mi)
    if prot is not None:
        skb_mi = CovariateProtector(skb_mi, prot)
        spaces.append({"selector": [skb_mi], "selector__base_selector__k": k_list})
    else:
        spaces.append({"selector": [skb_mi], "selector__k": k_list})

    rfe: Any = RFE(estimator=base_lr, step=0.1, importance_getter="named_steps.clf.coef_")
    if prot is not None:
        rfe = CovariateProtector(rfe, prot)
        spaces.append({"selector": [rfe], "selector__base_selector__n_features_to_select": rfe_n_list})
    else:
        spaces.append({"selector": [rfe], "selector__n_features_to_select": rfe_n_list})

    return spaces


def selector_spaces_from_key(key: str, seed: int, n_features: int, protected_indices: Optional[List[int]]) -> List[Dict[str, Any]]:
    from functools import partial
    key = str(key).lower().strip()
    if key not in _SELECTOR_KEYS:
        raise ValueError(f"Unknown selector key: {key}")
    prot = list(protected_indices) if protected_indices else None
    k_list = _safe_k_list(n_features)
    rfe_n_list = _safe_rfe_n_list(n_features)
    mi = partial(mutual_info_classif, random_state=int(seed))

    base_lr = SkPipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            solver="liblinear",
            class_weight="balanced",
            random_state=int(seed),
            max_iter=5000,
        )),
    ])

    if key == "passthrough":
        return [{"selector": ["passthrough"]}]
    if key == "var":
        sel: Any = VarianceThreshold()
        if prot is not None:
            sel = CovariateProtector(sel, prot)
            return [{"selector": [sel], "selector__base_selector__threshold": _DEFAULT_VAR_LIST}]
        return [{"selector": [sel], "selector__threshold": _DEFAULT_VAR_LIST}]
    if key == "corr":
        sel = CorrelationFilter()
        if prot is not None:
            sel = CovariateProtector(sel, prot)
            return [{"selector": [sel], "selector__base_selector__threshold": _DEFAULT_CORR_LIST}]
        return [{"selector": [sel], "selector__threshold": _DEFAULT_CORR_LIST}]
    if key == "kbest_f":
        sel = SelectKBest(score_func=f_classif)
        if prot is not None:
            sel = CovariateProtector(sel, prot)
            return [{"selector": [sel], "selector__base_selector__k": k_list}]
        return [{"selector": [sel], "selector__k": k_list}]
    if key == "kbest_mi":
        sel = SelectKBest(score_func=mi)
        if prot is not None:
            sel = CovariateProtector(sel, prot)
            return [{"selector": [sel], "selector__base_selector__k": k_list}]
        return [{"selector": [sel], "selector__k": k_list}]

    sel = RFE(estimator=base_lr, step=0.1, importance_getter="named_steps.clf.coef_")
    if prot is not None:
        sel = CovariateProtector(sel, prot)
        return [{"selector": [sel], "selector__base_selector__n_features_to_select": rfe_n_list}]
    return [{"selector": [sel], "selector__n_features_to_select": rfe_n_list}]


def build_sampler_spaces(seed: int, min_minority_size: int) -> List[Dict[str, Any]]:
    seed = int(seed)
    min_minority_size = int(min_minority_size)

    spaces: List[Dict[str, Any]] = [{"sampler": ["passthrough"]},
                                    {"sampler": [RandomOverSampler(random_state=seed)]},
                                    {"sampler": [RandomUnderSampler(random_state=seed)]}]

    k_max = min_minority_size - 1
    if k_max >= 1:
        base_k = [1, 2, 3, 5, 7]
        k_list = [k for k in base_k if k <= k_max] or [k_max]
        safe_m_neighbors = max(1, min(10, k_max))
        spaces.append({"sampler": [SMOTE(random_state=seed)], "sampler__k_neighbors": k_list})
        spaces.append(
            {
                "sampler": [BorderlineSMOTE(random_state=seed, m_neighbors=safe_m_neighbors)],
                "sampler__k_neighbors": k_list,
            }
        )
        spaces.append(
            {
                "sampler": [SVMSMOTE(random_state=seed, m_neighbors=safe_m_neighbors)],
                "sampler__k_neighbors": k_list,
            }
        )
        spaces.append({"sampler": [ADASYN(random_state=seed)], "sampler__n_neighbors": k_list})
    return spaces


def sampler_spaces_from_key(key: str, seed: int, min_minority_size: int) -> List[Dict[str, Any]]:
    key = str(key).lower().strip()
    if key not in _SAMPLER_KEYS:
        raise ValueError(f"Unknown sampler key: {key}")
    seed = int(seed)
    min_minority_size = int(min_minority_size)

    if key == "passthrough":
        return [{"sampler": ["passthrough"]}]
    if key == "over":
        return [{"sampler": [RandomOverSampler(random_state=seed)]}]
    if key == "under":
        return [{"sampler": [RandomUnderSampler(random_state=seed)]}]

    k_max = min_minority_size - 1
    if k_max < 1:
        raise ValueError("Insufficient minority observations for this sampler.")
    base_k = [1, 2, 3, 5, 7]
    k_list = [k for k in base_k if k <= k_max] or [k_max]
    safe_m_neighbors = max(1, min(10, k_max))

    if key == "smote":
        return [{"sampler": [SMOTE(random_state=seed)], "sampler__k_neighbors": k_list}]
    if key == "borderline_smote":
        return [
            {
                "sampler": [BorderlineSMOTE(random_state=seed, m_neighbors=safe_m_neighbors)],
                "sampler__k_neighbors": k_list,
            }
        ]
    if key == "svmsmote":
        return [
            {
                "sampler": [SVMSMOTE(random_state=seed, m_neighbors=safe_m_neighbors)],
                "sampler__k_neighbors": k_list,
            }
        ]
    return [{"sampler": [ADASYN(random_state=seed)], "sampler__n_neighbors": k_list}]


def build_per_model_param_list(
    selector_spaces: List[Dict[str, Any]],
    sampler_spaces: List[Dict[str, Any]],
    model_space: Any,
) -> List[Dict[str, Any]]:
    model_spaces = model_space if isinstance(model_space, list) else [model_space]
    plist: List[Dict[str, Any]] = []
    for ssel, ssam, smod in product(selector_spaces, sampler_spaces, model_spaces):
        d: Dict[str, Any] = {}
        d.update(ssel); d.update(ssam); d.update(smod)
        plist.append(d)
    return plist


def build_search(pipe: Any, search_cfg: SearchConfig, param_list: List[Dict[str, Any]], inner_cv: Any, scoring: str):
    method = str(search_cfg.method).lower().strip()
    if method == "grid":
        return GridSearchCV(
            estimator=pipe,
            param_grid=param_list,
            scoring=scoring,
            refit=True,
            cv=inner_cv,
            n_jobs=search_cfg.n_jobs,
            error_score=search_cfg.error_score,
        )
    return RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_list,
        n_iter=int(search_cfg.n_iter),
        scoring=scoring,
        refit=True,
        cv=inner_cv,
        n_jobs=search_cfg.n_jobs,
        random_state=int(search_cfg.random_state),
        error_score=search_cfg.error_score,
    )


def _search_uses_manual_cv(
    *,
    primary_metric: str,
    threshold_mode: str,
    metric_level: str,
    groups: Optional[np.ndarray],
) -> bool:
    scorer = get_scorer_name(primary_metric)
    metric_level = str(metric_level).lower().strip()
    return bool(
        (_is_group_aware(groups) and metric_level == "group")
        or (scorer == "balanced_accuracy" and str(threshold_mode).lower().strip() == "youden")
    )


def _candidate_param_iter(param_list: List[Dict[str, Any]], search_cfg: SearchConfig) -> List[Dict[str, Any]]:
    method = str(search_cfg.method).lower().strip()
    if method == "grid":
        return [dict(p) for p in ParameterGrid(param_list)]
    return [dict(p) for p in ParameterSampler(param_list, n_iter=int(search_cfg.n_iter), random_state=int(search_cfg.random_state))]


def _max_feasible_splits(y: np.ndarray, groups: Optional[np.ndarray]) -> int:
    y_ref = _split_reference_labels(y, groups)
    n0_ref, n1_ref = _class_counts_binary(y_ref)
    return int(min(n0_ref, n1_ref))


def make_adaptive_inner_cv(y: np.ndarray, groups: Optional[np.ndarray], seed: int, requested_splits: int):
    max_splits = _max_feasible_splits(y, groups)
    eff = min(int(requested_splits), int(max_splits))
    if eff < 2:
        raise ValueError("Insufficient independent participants for inner cross-validation.")
    return make_inner_cv(y, groups, seed=seed, n_splits=int(eff))


def _score_search_fold(
    *,
    y_true: np.ndarray,
    y_score_rows: np.ndarray,
    groups_val: Optional[np.ndarray],
    metric_level: str,
    primary_metric: str,
    threshold_mode: str,
    threshold: float,
    group_score_agg: str,
) -> float:
    scorer = get_scorer_name(primary_metric)
    metric_level = str(metric_level).lower().strip()
    threshold_mode = str(threshold_mode).lower().strip()

    if metric_level == "group" and groups_val is not None and _is_group_aware(groups_val):
        eval_val = _prepare_eval_units(y_true, groups_val, metric_level="group")
        y_eval = eval_val["unit_y"]
        unit_ids = eval_val["unit_ids"]
        row_to_unit = eval_val["row_to_unit"]
        y_score_eval = _aggregate_scores_by_unit(y_score_rows, row_to_unit, unit_ids, agg=group_score_agg)
    else:
        y_eval = np.asarray(y_true).astype(int).reshape(-1)
        y_score_eval = np.asarray(y_score_rows).astype(float).reshape(-1)

    if scorer == "roc_auc":
        if np.unique(y_eval).size < 2:
            return float("nan")
        try:
            return float(roc_auc_score(y_eval, y_score_eval))
        except Exception:
            return float("nan")

    thr = float(threshold) if threshold_mode == "youden" else 0.5
    y_pred_eval = (np.asarray(y_score_eval, dtype=float) >= thr).astype(int)
    return float(compute_binary_metrics(y_eval, y_pred_eval, y_score_eval).get("balanced_accuracy", float("nan")))


def _resolved_n_jobs(n_jobs: int, n_tasks: Optional[int] = None) -> int:
    try:
        n = int(n_jobs)
    except Exception:
        n = 1
    if n == 0:
        n = 1
    if n < 0:
        n = os.cpu_count() or 1
    n = max(1, n)
    if n_tasks is not None:
        n = min(n, max(1, int(n_tasks)))
    return n


def _outer_parallel_inner_n_jobs(requested_n_jobs: int, n_tasks: int) -> Tuple[int, int]:
    workers = _resolved_n_jobs(requested_n_jobs, n_tasks=n_tasks)
    inner_n_jobs = 1 if workers > 1 else int(requested_n_jobs)
    if inner_n_jobs == 0:
        inner_n_jobs = 1
    return workers, inner_n_jobs


def _t_based_seed_interval(values: np.ndarray, alpha: float = 0.05) -> Tuple[float, float, float, float, int]:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = int(vals.size)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), float("nan"), 0

    mean_v = float(np.mean(vals))
    sd_v = float(np.std(vals, ddof=1)) if n > 1 else float("nan")
    if n < 2:
        return mean_v, sd_v, float("nan"), float("nan"), n

    if _HAS_STUDENT_T and student_t is not None:
        t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df=n - 1))
    else:
        t_crit = 1.959963984540054
    half_width = t_crit * sd_v / math.sqrt(float(n))
    return mean_v, sd_v, mean_v - half_width, mean_v + half_width, n


def _evaluate_manual_search_candidate(
    *,
    cand_idx: int,
    params: Dict[str, Any],
    pipe_template: Any,
    split_indices: List[Tuple[np.ndarray, np.ndarray]],
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    primary_metric: str,
    threshold_mode: str,
    metric_level: str,
    group_score_agg: str,
    search_cfg: SearchConfig,
    requested_thr_splits: int,
) -> Dict[str, Any]:
    scorer = get_scorer_name(primary_metric)
    g = None if groups is None else np.asarray(groups).astype(object)
    split_scores: List[float] = []
    failed_splits = 0

    for split_idx, (itr, ival) in enumerate(split_indices):
        est = clone(pipe_template)
        if params:
            est.set_params(**params)

        X_itr, X_ival = X[itr], X[ival]
        y_itr, y_ival = y[itr], y[ival]
        g_itr = None if g is None else g[itr]
        g_ival = None if g is None else g[ival]

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("default")
                est.fit(X_itr, y_itr)
            y_score_rows = extract_binary_score_1d(est, X_ival)

            thr = 0.5
            if scorer == "balanced_accuracy" and str(threshold_mode).lower().strip() == "youden":
                thr_cv = make_adaptive_inner_cv(
                    y_itr,
                    g_itr,
                    seed=int(search_cfg.random_state) + cand_idx * 997 + split_idx,
                    requested_splits=requested_thr_splits,
                )
                if thr_cv is not None:
                    thr = tune_threshold_inner_cv(
                        estimator=est,
                        X_tr=X_itr,
                        y_tr=y_itr,
                        groups_tr=g_itr,
                        inner_cv=thr_cv,
                        metric_level=metric_level,
                        agg=group_score_agg,
                    )

            split_score = _score_search_fold(
                y_true=y_ival,
                y_score_rows=y_score_rows,
                groups_val=g_ival,
                metric_level=metric_level,
                primary_metric=primary_metric,
                threshold_mode=threshold_mode,
                threshold=thr,
                group_score_agg=group_score_agg,
            )
        except Exception:
            split_score = float("nan")
            failed_splits += 1

        split_scores.append(float(split_score))

    score_arr = np.asarray(split_scores, dtype=float)
    finite_mask = np.isfinite(score_arr)
    if failed_splits > 0 or (not np.all(finite_mask)):
        mean_score = -np.inf
    else:
        mean_score = float(np.mean(score_arr)) if score_arr.size > 0 else -np.inf
    return {
        "cand_idx": int(cand_idx),
        "mean_score": float(mean_score),
        "params": dict(params),
        "n_failed_splits": int((~finite_mask).sum()),
    }


def fit_with_search(
    *,
    pipe_template: Any,
    search_cfg: SearchConfig,
    param_list: List[Dict[str, Any]],
    inner_cv: Any,
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    primary_metric: str,
    threshold_mode: str,
    metric_level: str,
    group_score_agg: str,
    verbose: int = 0,
    model_tag: str = "model",
) -> Tuple[Any, Dict[str, Any]]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int).reshape(-1)
    g = None if groups is None else np.asarray(groups).astype(object)
    scorer = get_scorer_name(primary_metric)

    if not _search_uses_manual_cv(
        primary_metric=primary_metric,
        threshold_mode=threshold_mode,
        metric_level=metric_level,
        groups=g,
    ):
        search = build_search(clone(pipe_template), search_cfg, param_list, inner_cv, scoring=scorer)
        with warnings.catch_warnings():
            warnings.simplefilter("default")
            if _is_group_aware(g):
                search.fit(X, y, groups=g)
            else:
                search.fit(X, y)

        best_score = float(getattr(search, "best_score_", float("nan")))
        if not np.isfinite(best_score):
            raise ValueError("Search did not produce a finite best score.")
        return search.best_estimator_, dict(getattr(search, "best_params_", {}))

    candidates = _candidate_param_iter(param_list, search_cfg)
    if len(candidates) == 0:
        raise ValueError("No parameter candidates generated for manual search.")

    requested_thr_splits = int(getattr(inner_cv, "n_splits", 3))
    inner_groups = g if _is_group_aware(g) else None
    split_indices = [(np.asarray(tr), np.asarray(val)) for tr, val in inner_cv.split(X, y, groups=inner_groups)]

    manual_workers = _resolved_n_jobs(search_cfg.n_jobs, n_tasks=len(candidates))
    if manual_workers > 1 and len(candidates) > 1:
        eval_rows = Parallel(n_jobs=manual_workers, prefer="processes")(
            delayed(_evaluate_manual_search_candidate)(
                cand_idx=int(cand_idx),
                params=dict(params),
                pipe_template=pipe_template,
                split_indices=split_indices,
                X=X,
                y=y,
                groups=g,
                primary_metric=primary_metric,
                threshold_mode=threshold_mode,
                metric_level=metric_level,
                group_score_agg=group_score_agg,
                search_cfg=search_cfg,
                requested_thr_splits=requested_thr_splits,
            )
            for cand_idx, params in enumerate(candidates)
        )
    else:
        eval_rows = [
            _evaluate_manual_search_candidate(
                cand_idx=int(cand_idx),
                params=dict(params),
                pipe_template=pipe_template,
                split_indices=split_indices,
                X=X,
                y=y,
                groups=g,
                primary_metric=primary_metric,
                threshold_mode=threshold_mode,
                metric_level=metric_level,
                group_score_agg=group_score_agg,
                search_cfg=search_cfg,
                requested_thr_splits=requested_thr_splits,
            )
            for cand_idx, params in enumerate(candidates)
        ]

    eval_rows = [row for row in eval_rows if np.isfinite(float(row.get("mean_score", float("nan"))))]
    if len(eval_rows) == 0:
        raise ValueError("All parameter candidates failed during manual search.")

    best_score = -np.inf
    best_params: Dict[str, Any] = {}
    best_idx = -1
    for row in eval_rows:
        cand_idx = int(row.get("cand_idx", -1))
        mean_score = float(row.get("mean_score", -np.inf))
        params = dict(row.get("params", {}))
        if (mean_score > best_score) or (np.isclose(mean_score, best_score, equal_nan=False) and (best_idx < 0 or cand_idx < best_idx)):
            best_score = mean_score
            best_params = params
            best_idx = cand_idx

    if not np.isfinite(best_score):
        raise ValueError("All candidate configurations failed inner validation.")
    best_est = clone(pipe_template)
    if best_params:
        best_est.set_params(**best_params)
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        best_est.fit(X, y)

    if verbose >= 2:
        mode = "manual-group" if (_is_group_aware(g) and str(metric_level).lower().strip() == "group") else "manual-threshold"
        print(f"[{model_tag}] selected via {mode} search: score={best_score:.6f}, params={best_params}, workers={manual_workers}")

    return best_est, best_params


def make_pipeline_template(clf: Any) -> ImbPipeline:
    return ImbPipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("selector", "passthrough"),
        ("scaler", StandardScaler()),
        ("sampler", "passthrough"),
        ("clf", clone(clf)),
    ])


def _find_all_files(root_dir: str, filename: str) -> List[str]:
    hits: List[str] = []
    for r, _, files in os.walk(root_dir):
        if filename in files:
            hits.append(os.path.join(r, filename))
    return hits


def aggregate_across_seeds(root_out: str) -> None:
    """Aggregate per-seed summary_by_model.xlsx files across seed_* directories."""
    seed_dirs = sorted([d for d in os.listdir(root_out) if d.startswith("seed_") and os.path.isdir(os.path.join(root_out, d))])
    if not seed_dirs:
        return

    summary_map: Dict[str, List[Tuple[int, str]]] = {}
    for seed_dir in seed_dirs:
        seed_path = os.path.join(root_out, seed_dir)
        try:
            seed = int(seed_dir.replace("seed_", ""))
        except Exception:
            continue
        for path in _find_all_files(seed_path, "summary_by_model.xlsx"):
            rel = os.path.relpath(path, seed_path)
            summary_map.setdefault(rel, []).append((seed, path))

    if not summary_map:
        return

    all_rows: List[pd.DataFrame] = []
    for rel, items in sorted(summary_map.items()):
        for seed, path in sorted(items, key=lambda x: x[0]):
            try:
                df = pd.read_excel(path)
            except Exception:
                continue
            df.insert(0, "seed", int(seed))
            df.insert(1, "summary_relpath", rel)
            all_rows.append(df)

    if not all_rows:
        return

    all_df = pd.concat(all_rows, ignore_index=True)
    save_dataframe_xlsx(all_df, os.path.join(root_out, "aggregate_across_seeds.xlsx"), index=False)

    agg_dict = {}
    for col in [
        "pooled_auc",
        "pooled_accuracy",
        "pooled_balanced_accuracy",
        "pooled_sensitivity",
        "pooled_specificity",
        "pooled_precision",
        "pooled_f1",
        "mean_auc",
        "mean_accuracy",
        "mean_balanced_accuracy",
        "mean_sensitivity",
        "mean_specificity",
        "mean_precision",
        "mean_f1",
        "sd_auc",
        "sd_accuracy",
        "sd_balanced_accuracy",
        "sd_sensitivity",
        "sd_specificity",
        "sd_precision",
        "sd_f1",
        "pooled_roc_auc",
        "mean_roc_auc",
        "sd_roc_auc",
    ]:
        if col in all_df.columns:
            agg_dict[f"mean_{col}"] = (col, "mean")
            agg_dict[f"sd_{col}"] = (col, "std")

    if agg_dict:
        grp = all_df.groupby(["summary_relpath", "model"], dropna=False)
        agg = grp.agg(**agg_dict).reset_index()
        save_dataframe_xlsx(agg, os.path.join(root_out, "aggregate_across_seeds_by_model.xlsx"), index=False)

    meta_dir = ensure_dir(os.path.join(root_out, "meta_across_seeds"))
    for rel, items in sorted(summary_map.items()):
        dfs = []
        for seed, path in sorted(items, key=lambda x: x[0]):
            try:
                df = pd.read_excel(path)
            except Exception:
                continue
            df.insert(0, "seed", int(seed))
            dfs.append(df)
        if not dfs:
            continue

        seed_df = pd.concat(dfs, ignore_index=True)
        safe_tag = rel.replace(os.sep, "__").replace("/", "__").replace("\\", "__")
        save_dataframe_xlsx(seed_df, os.path.join(meta_dir, f"{safe_tag}__all_seeds.xlsx"), index=False)

        if "primary_metric" in seed_df.columns and seed_df["primary_metric"].nunique() == 1:
            pm = str(seed_df["primary_metric"].iloc[0])
        else:
            pm = "roc_auc"

        best_key = "pooled_auc" if pm == "roc_auc" else "pooled_balanced_accuracy"
        if best_key not in seed_df.columns:
            best_key = "mean_auc" if pm == "roc_auc" else "mean_balanced_accuracy"

        best_rows = []
        for seed in sorted(seed_df["seed"].unique()):
            sub = sort_summary_by_primary_metric(seed_df.loc[seed_df["seed"] == seed], pm)
            if len(sub) == 0:
                continue
            best_rows.append({"seed": int(seed), "best_model": str(sub.iloc[0]["model"]), best_key: float(sub.iloc[0][best_key])})
        best_df = pd.DataFrame(best_rows)
        if len(best_df) > 0:
            save_dataframe_xlsx(best_df, os.path.join(meta_dir, f"{safe_tag}__best_model_by_seed.xlsx"), index=False)
            freq_df = best_df["best_model"].value_counts().reset_index()
            freq_df.columns = ["model", "best_count"]
            save_dataframe_xlsx(freq_df, os.path.join(meta_dir, f"{safe_tag}__best_model_frequency.xlsx"), index=False)

        metric_cols = [
            c for c in [
                "pooled_auc",
                "pooled_accuracy",
                "pooled_balanced_accuracy",
                "pooled_sensitivity",
                "pooled_specificity",
                "pooled_precision",
                "pooled_f1",
                "mean_auc",
                "mean_accuracy",
                "mean_balanced_accuracy",
                "mean_sensitivity",
                "mean_specificity",
                "mean_precision",
                "mean_f1",
                "sd_auc",
                "sd_accuracy",
                "sd_balanced_accuracy",
                "sd_sensitivity",
                "sd_specificity",
                "sd_precision",
                "sd_f1",
                "pooled_roc_auc",
                "mean_roc_auc",
                "sd_roc_auc",
            ] if c in seed_df.columns
        ]

        agg_rows = []
        for model in sorted(seed_df["model"].astype(str).unique()):
            sub = seed_df.loc[seed_df["model"].astype(str) == model]
            row: Dict[str, Any] = {"model": model, "n_seeds": int(sub["seed"].nunique()), "best_key": best_key}
            for c in metric_cols:
                vals = sub[c].astype(float).values
                vals = vals[np.isfinite(vals)]
                if len(vals) == 0:
                    row[f"{c}_mean_over_seeds"] = np.nan
                    row[f"{c}_sd_over_seeds"] = np.nan
                    row[f"{c}_q025_over_seeds"] = np.nan
                    row[f"{c}_q975_over_seeds"] = np.nan
                    row[f"{c}_t95_low_over_seeds"] = np.nan
                    row[f"{c}_t95_high_over_seeds"] = np.nan
                    row[f"{c}_n_valid_seeds"] = 0
                else:
                    mean_v, sd_v, ci_low, ci_high, n_valid = _t_based_seed_interval(vals, alpha=0.05)
                    row[f"{c}_mean_over_seeds"] = mean_v
                    row[f"{c}_sd_over_seeds"] = sd_v
                    row[f"{c}_q025_over_seeds"] = float(np.percentile(vals, 2.5))
                    row[f"{c}_q975_over_seeds"] = float(np.percentile(vals, 97.5))
                    row[f"{c}_t95_low_over_seeds"] = ci_low
                    row[f"{c}_t95_high_over_seeds"] = ci_high
                    row[f"{c}_n_valid_seeds"] = int(n_valid)

            row["ci_metric"] = best_key
            row["ci_method"] = "t_based_95_over_seeds"
            row["ci_low"] = row.get(f"{best_key}_t95_low_over_seeds", np.nan)
            row["ci_high"] = row.get(f"{best_key}_t95_high_over_seeds", np.nan)
            agg_rows.append(row)

        if agg_rows:
            meta_summary_df = pd.DataFrame(agg_rows).sort_values(f"{best_key}_mean_over_seeds", ascending=False)
            save_dataframe_xlsx(meta_summary_df, os.path.join(meta_dir, f"{safe_tag}__meta_summary_by_model.xlsx"), index=False)

def _parse_csv_list(s: Optional[str]) -> Optional[List[str]]:
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None
    return [x.strip() for x in s.split(",") if x.strip()]


def _parse_int_list_csv(s: str) -> List[int]:
    s = str(s).strip()
    if not s:
        return [42]
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def parse_ablation_sets(s: str) -> List[Tuple[str, str]]:
    s = str(s).strip()
    if not s:
        return [("ALL", ".*")]
    out: List[Tuple[str, str]] = []
    for chunk in s.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" not in chunk:
            raise ValueError(f"Invalid ablation set '{chunk}'. Expected NAME:REGEX.")
        name, rx = chunk.split(":", 1)
        name = name.strip()
        rx = rx.strip()
        if not name:
            raise ValueError(f"Invalid ablation set '{chunk}': empty name.")
        if not rx:
            raise ValueError(f"Invalid ablation set '{chunk}': empty regex.")
        out.append((name, rx))
    return out if out else [("ALL", ".*")]


def _is_group_aware(groups: Optional[np.ndarray]) -> bool:
    if groups is None:
        return False
    g = np.asarray(groups)
    return np.unique(g).size != g.shape[0]


class _ParticipantKFold(StratifiedGroupKFold):
    """Stratify participants and then expand each partition to its rows."""

    def split(self, X, y, groups=None):
        if groups is None or len(groups) != len(y) or pd.isna(groups).any():
            raise ValueError("One nonmissing participant key is required per row.")
        codes, keys = pd.factorize(np.asarray(groups), sort=False)
        labels = pd.Series(y).groupby(codes, sort=True)
        if (labels.nunique() != 1).any():
            raise ValueError("Inconsistent outcome within a participant.")
        splitter = StratifiedKFold(self.n_splits, shuffle=self.shuffle, random_state=self.random_state)
        for train, test in splitter.split(keys, labels.first().to_numpy()):
            yield np.flatnonzero(np.isin(codes, train)), np.flatnonzero(np.isin(codes, test))


def make_outer_splits(X: np.ndarray, y: np.ndarray, groups: Optional[np.ndarray], cfg: CVConfig) -> List[Tuple[np.ndarray, np.ndarray]]:
    if cfg.outer_repeats < 1 or cfg.outer_splits < 2 or cfg.outer_splits > _max_feasible_splits(y, groups):
        raise ValueError("Infeasible outer cross-validation configuration.")
    if _is_group_aware(groups):
        splits = []
        for rep in range(int(cfg.outer_repeats)):
            splitter = _ParticipantKFold(cfg.outer_splits, shuffle=True, random_state=int(cfg.seed) + rep)
            splits.extend(splitter.split(X, y, groups=groups))
        return splits
    splitter = RepeatedStratifiedKFold(n_splits=cfg.outer_splits, n_repeats=cfg.outer_repeats, random_state=cfg.seed)
    return list(splitter.split(X, y))


def make_inner_cv(y: np.ndarray, groups: Optional[np.ndarray], seed: int, n_splits: int):
    cls = _ParticipantKFold if _is_group_aware(groups) else StratifiedKFold
    return cls(n_splits=int(n_splits), shuffle=True, random_state=int(seed))


def get_scorer_name(primary_metric: str) -> str:
    pm = str(primary_metric).lower().strip()
    if pm in {"roc_auc", "auc", "roc"}:
        return "roc_auc"
    if pm in {"balanced_accuracy", "bacc", "bal_acc"}:
        return "balanced_accuracy"
    raise ValueError(f"Unsupported primary_metric: {primary_metric}")


def get_model_rank_keys(primary_metric: str) -> Tuple[str, str]:
    scorer = get_scorer_name(primary_metric)
    if scorer == "roc_auc":
        return "pooled_auc", "mean_auc"
    return "pooled_balanced_accuracy", "mean_balanced_accuracy"


def sort_summary_by_primary_metric(df: pd.DataFrame, primary_metric: str) -> pd.DataFrame:
    rank_key, fallback_key = get_model_rank_keys(primary_metric)
    sort_cols = [c for c in [rank_key, fallback_key] if c in df.columns]
    if not sort_cols or df.empty:
        return df
    ascending = [False] * len(sort_cols)
    if rank_key == "pooled_auc" and "sd_auc" in df:
        sort_cols.append("sd_auc")
        ascending.append(True)
    return df.sort_values(sort_cols, ascending=ascending, kind="stable").reset_index(drop=True)


def _class_counts_binary(y: np.ndarray) -> Tuple[int, int]:
    y = np.asarray(y).astype(int).reshape(-1)
    return int(np.sum(y == 0)), int(np.sum(y == 1))


def _split_reference_labels(y: np.ndarray, groups: Optional[np.ndarray]) -> np.ndarray:
    y = np.asarray(y).astype(int).reshape(-1)
    if groups is None or not _is_group_aware(groups):
        return y
    g = np.asarray(groups).astype(object)
    return pd.DataFrame({"g": g, "y": y}).groupby("g", sort=False)["y"].first().values.astype(int)


def compute_effective_cv_config(y: np.ndarray, groups: Optional[np.ndarray], cfg: CVConfig) -> CVConfig:
    """
    Clamp outer/inner split counts to values that are feasible for the current dataset.

    - outer_splits must not exceed the minority count in the splitting unit
      (rows for row-level CV, groups for group-aware CV).
    - inner_splits must not exceed the minimum expected minority count inside the
      outer-training partition.

    This prevents hidden fold failures and makes the run configuration explicit.
    """
    y = np.asarray(y).astype(int).reshape(-1)
    y_ref = _split_reference_labels(y, groups)
    n0_ref, n1_ref = _class_counts_binary(y_ref)
    min_ref = min(n0_ref, n1_ref)
    if min_ref < 2:
        raise ValueError(f"At least two samples/groups per class are required for CV. Got class counts={n0_ref}/{n1_ref}.")

    outer_req = int(cfg.outer_splits)
    outer_eff = min(outer_req, min_ref)
    if outer_eff < 2:
        raise ValueError(f"Effective outer_splits became {outer_eff}. Reduce task sparsity or change data.")

    min_inner_available = int(math.floor(min_ref * (outer_eff - 1) / float(outer_eff)))
    inner_req = int(cfg.inner_splits)
    inner_eff = min(inner_req, min_inner_available)
    if inner_eff < 2:
        raise ValueError(
            f"Effective inner_splits became {inner_eff} after accounting for the outer-training partition. "
            f"Requested outer_splits={outer_req}, inner_splits={inner_req}, minority split-unit count={min_ref}."
        )

    return CVConfig(
        outer_splits=int(outer_eff),
        outer_repeats=int(cfg.outer_repeats),
        inner_splits=int(inner_eff),
        seed=int(cfg.seed),
    )


def estimate_safe_inner_train_minority_rows(y: np.ndarray, cfg: CVConfig) -> int:
    """
    Conservative lower bound on the minority-row count inside an inner-training fold.
    Used to cap k-neighbors for SMOTE-like samplers and avoid invalid candidates.
    """
    y = np.asarray(y).astype(int).reshape(-1)
    n0_row, n1_row = _class_counts_binary(y)
    min_rows = min(n0_row, n1_row)

    outer_eff = int(cfg.outer_splits)
    inner_eff = int(cfg.inner_splits)

    after_outer = int(math.floor(min_rows * (outer_eff - 1) / float(outer_eff)))
    after_inner = int(math.floor(after_outer * (inner_eff - 1) / float(inner_eff)))
    return max(1, int(after_inner))


def compute_min_inner_train_minority_rows(
    y: np.ndarray,
    groups: Optional[np.ndarray],
    cfg: CVConfig,
    outer_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> int:
    """Exact minimum minority-row count across realized inner-train folds."""

    y = np.asarray(y).astype(int).reshape(-1)
    g = None if groups is None else np.asarray(groups).astype(object)
    min_rows: Optional[int] = None

    for fold_idx, (tr_idx, _) in enumerate(outer_splits):
        y_tr = y[tr_idx]
        g_tr = None if g is None else g[tr_idx]
        inner_cv = make_inner_cv(y_tr, g_tr, seed=int(cfg.seed) + 1000 + fold_idx, n_splits=int(cfg.inner_splits))
        inner_groups = g_tr if _is_group_aware(g_tr) else None
        X_dummy = np.zeros((y_tr.shape[0], 1), dtype=float)
        for itr, _ in inner_cv.split(X_dummy, y_tr, groups=inner_groups):
            n0, n1 = _class_counts_binary(y_tr[np.asarray(itr)])
            cur = int(min(n0, n1))
            min_rows = cur if min_rows is None else min(min_rows, cur)

    if min_rows is None:
        return estimate_safe_inner_train_minority_rows(y, cfg)
    return max(1, int(min_rows))


def compute_min_threshold_tuning_train_minority_rows(
    y: np.ndarray,
    groups: Optional[np.ndarray],
    cfg: CVConfig,
    outer_splits: List[Tuple[np.ndarray, np.ndarray]],
) -> int:
    """Minimum minority-row count inside threshold-tuning train folds."""

    y = np.asarray(y).astype(int).reshape(-1)
    g = None if groups is None else np.asarray(groups).astype(object)
    min_rows: Optional[int] = None

    for fold_idx, (tr_idx, _) in enumerate(outer_splits):
        y_tr = y[tr_idx]
        g_tr = None if g is None else g[tr_idx]
        inner_cv = make_inner_cv(y_tr, g_tr, seed=int(cfg.seed) + 1000 + fold_idx, n_splits=int(cfg.inner_splits))
        inner_groups = g_tr if _is_group_aware(g_tr) else None
        X_dummy = np.zeros((y_tr.shape[0], 1), dtype=float)

        for inner_split_idx, (itr, _) in enumerate(inner_cv.split(X_dummy, y_tr, groups=inner_groups)):
            y_itr = y_tr[np.asarray(itr)]
            g_itr = None if g_tr is None else g_tr[np.asarray(itr)]
            thr_cv = make_adaptive_inner_cv(
                y_itr,
                g_itr,
                seed=int(cfg.seed) + 5000 + fold_idx * 100 + inner_split_idx,
                requested_splits=int(cfg.inner_splits),
            )
            if thr_cv is None:
                n0, n1 = _class_counts_binary(y_itr)
                cur = int(min(n0, n1))
                min_rows = cur if min_rows is None else min(min_rows, cur)
                continue

            thr_groups = g_itr if _is_group_aware(g_itr) else None
            X_dummy_thr = np.zeros((y_itr.shape[0], 1), dtype=float)
            for thr_itr, _ in thr_cv.split(X_dummy_thr, y_itr, groups=thr_groups):
                n0, n1 = _class_counts_binary(y_itr[np.asarray(thr_itr)])
                cur = int(min(n0, n1))
                min_rows = cur if min_rows is None else min(min_rows, cur)

    if min_rows is None:
        return 1
    return max(1, int(min_rows))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = np.clip(x, -50, 50)
    return 1.0 / (1.0 + np.exp(-x))


def extract_binary_score_1d(estimator: Any, X: np.ndarray, pos_label: int = 1) -> np.ndarray:
    classes = getattr(estimator, "classes_", None)

    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        proba = np.asarray(proba)
        if proba.ndim == 2:
            if classes is None:
                return proba[:, int(pos_label)].astype(float)
            classes_list = list(classes)
            if int(pos_label) not in classes_list:
                raise ValueError(f"pos_label={pos_label} not in estimator.classes_={classes_list}")
            return proba[:, classes_list.index(int(pos_label))].astype(float)

    if hasattr(estimator, "decision_function"):
        dec = np.asarray(estimator.decision_function(X)).reshape(-1).astype(float)
        if classes is not None and len(classes) == 2 and int(pos_label) == int(classes[0]):
            dec = -dec
        return _sigmoid(dec)

    pred = estimator.predict(X)
    return np.asarray(pred).astype(float).reshape(-1)


# Optimize decision threshold via Youden's J exclusively on outer-training predictions.
def choose_threshold_youden(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    if np.unique(y_true).size != 2 or not np.isfinite(y_score).all():
        raise ValueError("Youden calibration requires both classes and finite validation scores.")
    fpr, tpr, thresholds = roc_curve(y_true, y_score, drop_intermediate=False)
    finite = np.isfinite(thresholds)
    return float(thresholds[finite][np.argmax((tpr - fpr)[finite])])


def _prepare_eval_units(y: np.ndarray, groups: Optional[np.ndarray], metric_level: str) -> Dict[str, Any]:
    metric_level = str(metric_level).lower().strip()
    if metric_level not in {"row", "group"}:
        raise ValueError("metric_level must be row or group")

    y = np.asarray(y).astype(int).reshape(-1)

    if metric_level == "row" or groups is None:
        if groups is not None:
            g = np.asarray(groups).astype(object)
            if np.unique(g).size == y.shape[0]:
                unit_ids = g.copy()
            else:
                unit_ids = np.array([str(i) for i in range(y.shape[0])], dtype=object)
        else:
            unit_ids = np.array([str(i) for i in range(y.shape[0])], dtype=object)
        return {"metric_level": "row", "unit_ids": unit_ids, "unit_y": y.copy(), "row_to_unit": unit_ids}

    g = np.asarray(groups).astype(object)
    df_map = pd.DataFrame({"g": g, "y": y})
    y_by_g = df_map.groupby("g", sort=False)["y"].nunique()
    bad = y_by_g[y_by_g > 1]
    if len(bad) > 0:
        raise ValueError(f"Inconsistent labels within groups: {bad.index.tolist()[:5]} ...")

    unit_ids = df_map.groupby("g", sort=False).size().index.values.astype(object)
    unit_y = df_map.groupby("g", sort=False)["y"].first().values.astype(int)
    return {"metric_level": "group", "unit_ids": unit_ids, "unit_y": unit_y, "row_to_unit": g}


def _aggregate_scores_by_unit(y_score_rows: np.ndarray, row_to_unit: np.ndarray, unit_ids: np.ndarray, agg: str = "mean") -> np.ndarray:
    agg = str(agg).lower().strip()
    if agg not in {"mean", "median"}:
        raise ValueError("agg must be mean or median")
    df = pd.DataFrame({"unit": row_to_unit.astype(object), "score": np.asarray(y_score_rows, dtype=float)})
    if agg == "mean":
        s = df.groupby("unit", sort=False)["score"].mean()
    else:
        s = df.groupby("unit", sort=False)["score"].median()
    return s.reindex(unit_ids).values.astype(float)


def tune_threshold_inner_cv(
    estimator: Any,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: Optional[np.ndarray],
    inner_cv: Any,
    metric_level: str,
    agg: str = "mean",
) -> float:
    y_tr = np.asarray(y_tr).astype(int)
    if inner_cv is None or np.unique(y_tr).size < 2:
        raise ValueError("Threshold calibration requires a valid inner split and both classes.")
    group_aware = _is_group_aware(groups_tr)
    oof_scores = np.full(len(y_tr), np.nan)
    used = np.zeros(len(y_tr), dtype=int)
    for itr, ival in inner_cv.split(X_tr, y_tr, groups=groups_tr if group_aware else None):
        if np.intersect1d(itr, ival).size or (group_aware and np.intersect1d(groups_tr[itr], groups_tr[ival]).size):
            raise ValueError("Overlapping training and calibration partitions.")
        est = clone(estimator).fit(X_tr[itr], y_tr[itr])
        oof_scores[ival] = extract_binary_score_1d(est, X_tr[ival])
        used[ival] += 1
    if not np.all(used == 1) or not np.isfinite(oof_scores).all():
        raise ValueError("Every training observation needs one finite calibration score.")

    if str(metric_level).lower().strip() == "group" and group_aware and groups_tr is not None:
        eval_info = _prepare_eval_units(y_tr, groups_tr, metric_level="group")
        y_unit = eval_info["unit_y"]
        unit_ids = eval_info["unit_ids"]
        row_to_unit = eval_info["row_to_unit"]
        score_unit = _aggregate_scores_by_unit(oof_scores, row_to_unit, unit_ids, agg=agg)
        return choose_threshold_youden(y_unit, score_unit)

    return choose_threshold_youden(y_tr, oof_scores)


def _selection_mask(selector, n_features: int) -> np.ndarray:
    if selector is None or selector == "passthrough":
        return np.ones(n_features, dtype=bool)
    mask = np.asarray(selector.get_support(), dtype=bool)
    if mask.shape != (n_features,) or not mask.any():
        raise ValueError("Cannot align selected features with original predictors.")
    return mask


def _component_key(obj: Any) -> str:
    if obj is None:
        return "None"
    if isinstance(obj, str):
        return obj
    name = obj.__class__.__name__
    if isinstance(obj, CovariateProtector):
        try:
            base = obj.base_selector.__class__.__name__
            return f"CovariateProtector[{base}]"
        except Exception:
            return name
    return name


def nested_cv_evaluate(
    *,
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    feature_names: List[str],
    cfg: CVConfig,
    search_cfg: SearchConfig,
    pipe_template: Any,
    param_list: List[Dict[str, Any]],
    primary_metric: str,
    threshold_mode: str,
    metric_level: str,
    outer_splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    model_tag: str = "model",
    verbose: int = 0,
    n_jobs_inner: int = 1,
    group_score_agg: str = "mean",
) -> Dict[str, Any]:
    """
    Returns:
      fold_metrics_df
      y_unit, oof_pred, oof_score
      pooled_auc
      feature_freq_df, selector_counts_df, sampler_counts_df
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if y.ndim != 1 or not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
        raise ValueError("Expected two exact binary classes.")
    y = y.astype(int)
    if X.shape != (len(y), len(feature_names)) or np.isinf(X).any() or len(set(feature_names)) != len(feature_names):
        raise ValueError("Check matrix dimensions, feature names and infinite values.")
    g = None if groups is None else np.asarray(groups, dtype=object)
    if g is not None:
        if g.shape != y.shape or pd.isna(g).any():
            raise ValueError("Invalid participant keys.")
        g = g.astype(str)
        if (pd.Series(y).groupby(g).nunique() != 1).any():
            raise ValueError("Inconsistent labels within groups.")
    metric_level = str(metric_level).lower().strip()
    eval_info = _prepare_eval_units(y, g, metric_level=metric_level)
    unit_ids = eval_info["unit_ids"]
    row_to_unit_all = eval_info["row_to_unit"]
    if outer_splits is None:
        outer_splits = make_outer_splits(X, y, g, cfg)
    if len(outer_splits) != cfg.outer_splits * cfg.outer_repeats:
        raise ValueError("Unexpected number of outer folds.")
    for rep in range(cfg.outer_repeats):
        block = outer_splits[rep*cfg.outer_splits:(rep+1)*cfg.outer_splits]
        if not np.array_equal(np.sort(np.concatenate([te for _, te in block])), np.arange(len(y))):
            raise ValueError("Each observation must be held out once per repeat.")
        for tr, te in block:
            if not np.array_equal(np.sort(np.concatenate([tr, te])), np.arange(len(y))):
                raise ValueError("Invalid outer partition.")
            if g is not None and np.intersect1d(g[tr], g[te]).size:
                raise ValueError("A participant occurs in both training and testing.")
            if min(np.unique(y[tr]).size, np.unique(y[te]).size) < 2:
                raise ValueError("Each partition requires both outcome classes.")
    fold_rows: List[Dict[str, Any]] = []

    feat_counts = np.zeros(len(feature_names), dtype=float)
    selector_counts: Dict[str, int] = {}
    sampler_counts: Dict[str, int] = {}

    oof_long: List[Dict[str, Any]] = []

    for fold_idx, (tr_idx, te_idx) in enumerate(outer_splits):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        g_tr = None if g is None else g[tr_idx]
        g_te = None if g is None else g[te_idx]

        inner_seed = int(cfg.seed) + 1000 + fold_idx
        inner_cv = make_adaptive_inner_cv(y_tr, g_tr, seed=inner_seed, requested_splits=int(cfg.inner_splits))

        per_search_cfg = SearchConfig(
            method=search_cfg.method,
            n_iter=search_cfg.n_iter,
            n_jobs=int(n_jobs_inner),
            random_state=int(search_cfg.random_state) + fold_idx,
            error_score=search_cfg.error_score,
        )

        try:
            best_est, best_params = fit_with_search(
                pipe_template=clone(pipe_template),
                search_cfg=per_search_cfg,
                param_list=param_list,
                inner_cv=inner_cv,
                X=X_tr,
                y=y_tr,
                groups=g_tr,
                primary_metric=primary_metric,
                threshold_mode=threshold_mode,
                metric_level=metric_level,
                group_score_agg=group_score_agg,
                verbose=verbose,
                model_tag=f"{model_tag}/outer{fold_idx}",
            )
        except Exception as exc:
            raise RuntimeError(f"{model_tag}, outer fold {fold_idx}: model selection failed.") from exc

        thr = 0.5
        if str(threshold_mode).lower().strip() == "youden":
            thr = tune_threshold_inner_cv(
                estimator=best_est,
                X_tr=X_tr,
                y_tr=y_tr,
                groups_tr=g_tr,
                inner_cv=inner_cv,
                metric_level=metric_level,
                agg=group_score_agg,
            )

        y_score_rows = extract_binary_score_1d(best_est, X_te)
        if not np.isfinite(y_score_rows).all():
            raise ValueError("Nonfinite held-out score.")
        if metric_level == "group" and _is_group_aware(g_te) and g_te is not None:
            eval_te = _prepare_eval_units(y_te, g_te, metric_level="group")
            unit_ids_te = eval_te["unit_ids"]
            y_unit_te = eval_te["unit_y"]
            row_to_unit_te = eval_te["row_to_unit"]
            score_unit_te = _aggregate_scores_by_unit(y_score_rows, row_to_unit_te, unit_ids_te, agg=group_score_agg)
            y_pred_unit = (score_unit_te >= thr).astype(int)

            m = compute_binary_metrics(y_unit_te, y_pred_unit, score_unit_te)
            n_units = int(len(y_unit_te))
            n_pos = int(np.sum(y_unit_te == 1))
            n_neg = int(np.sum(y_unit_te == 0))

            for uid, yt, ys, yp in zip(unit_ids_te, y_unit_te, score_unit_te, y_pred_unit):
                oof_long.append({"unit_id": str(uid), "y_true": int(yt), "y_score": float(ys), "y_pred": int(yp)})

        else:
            y_pred_rows = (y_score_rows >= thr).astype(int)
            m = compute_binary_metrics(y_te, y_pred_rows, y_score_rows)
            n_units = int(len(y_te))
            n_pos = int(np.sum(y_te == 1))
            n_neg = int(np.sum(y_te == 0))

            unit_ids_te = row_to_unit_all[te_idx] if row_to_unit_all is not None else np.array(te_idx, dtype=object)
            for uid, yt, ys, yp in zip(unit_ids_te, y_te, y_score_rows, y_pred_rows):
                oof_long.append({"unit_id": str(uid), "y_true": int(yt), "y_score": float(ys), "y_pred": int(yp)})

        steps = getattr(best_est, "named_steps", {})
        sel_key = _component_key(steps.get("selector", None))
        sam_key = _component_key(steps.get("sampler", None))
        selector_counts[sel_key] = selector_counts.get(sel_key, 0) + 1
        sampler_counts[sam_key] = sampler_counts.get(sam_key, 0) + 1

        mask = _selection_mask(steps.get("selector"), len(feature_names))
        feat_counts += mask
        n_selected = int(mask.sum())

        fold_rows.append({
            "model": str(model_tag),
            "split_index": int(fold_idx),
            "repeat": int(fold_idx // max(1, int(cfg.outer_splits))),
            "fold_within_repeat": int(fold_idx % max(1, int(cfg.outer_splits))),
            "fold": int(fold_idx),
            "threshold": float(thr),
            "best_selector": sel_key,
            "best_sampler": sam_key,
            "best_params": json.dumps(json_sanitize(best_params), ensure_ascii=False),
            "n_selected_features": n_selected,
            "n_test_units": n_units,
            "n_test_pos": n_pos,
            "n_test_neg": n_neg,
            **{k: float(v) for k, v in m.items()},
        })

    fold_df = pd.DataFrame(fold_rows)

    # Realign aggregated out-of-fold predictions to unit_ids to preserve row-label correspondence.
    oof_df = pd.DataFrame(oof_long)
    if (oof_df.groupby("unit_id").size() != cfg.outer_repeats).any():
        raise RuntimeError("Incorrect number of predictions per evaluation unit.")
    score_by_unit = oof_df.groupby("unit_id", sort=False)["y_score"].mean()
    true_by_unit = oof_df.groupby("unit_id", sort=False)["y_true"].first()
    pred_by_unit = oof_df.groupby("unit_id", sort=False)["y_pred"].mean()

    unit_id_index = pd.Index([str(u) for u in unit_ids], dtype=object)
    score_by_unit = score_by_unit.reindex(unit_id_index)
    true_by_unit = true_by_unit.reindex(unit_id_index)
    pred_by_unit = pred_by_unit.reindex(unit_id_index)

    if score_by_unit.isna().any() or true_by_unit.isna().any() or pred_by_unit.isna().any():
        missing = unit_id_index[score_by_unit.isna() | true_by_unit.isna() | pred_by_unit.isna()].tolist()
        raise RuntimeError(f"OOF aggregation missing predictions for unit_ids: {missing[:10]}")

    y_unit_out = true_by_unit.values.astype(int)
    oof_score = score_by_unit.values.astype(float)
    oof_pred = (pred_by_unit.values >= 0.5).astype(int)

    pooled_auc = float("nan")
    try:
        pooled_auc = float(roc_auc_score(y_unit_out, oof_score))
    except Exception:
        pooled_auc = float("nan")

    feat_freq_df = pd.DataFrame({"feature": feature_names, "freq": feat_counts / max(1, len(outer_splits))})
    feat_freq_df = feat_freq_df.sort_values("freq", ascending=False).reset_index(drop=True)

    selector_df = pd.DataFrame({"selector": list(selector_counts.keys()), "count": list(selector_counts.values())}).sort_values("count", ascending=False)
    sampler_df = pd.DataFrame({"sampler": list(sampler_counts.keys()), "count": list(sampler_counts.values())}).sort_values("count", ascending=False)

    return {
        "fold_metrics_df": fold_df,
        "unit_ids": unit_ids,
        "y_unit": y_unit_out,
        "oof_pred": oof_pred,
        "oof_score": oof_score,
        "pooled_auc": pooled_auc,
        "feature_freq_df": feat_freq_df,
        "selector_counts_df": selector_df,
        "sampler_counts_df": sampler_df,
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    n_boot: int,
    seed: int,
) -> Dict[str, Tuple[float, float]]:
    rng = np.random.default_rng(int(seed))
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    y_score = np.asarray(y_score).astype(float)
    n = y_true.shape[0]
    metric_keys = ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "precision", "f1", "auc"]
    if int(n_boot) <= 0:
        return {k: (float("nan"), float("nan")) for k in metric_keys}
    if n <= 1:
        return {k: (float("nan"), float("nan")) for k in metric_keys}
    if n < 30:
        warnings.warn(
            "Bootstrap percentile CIs may be unstable when fewer than 30 evaluation units are available.",
            stacklevel=2,
        )

    metrics = {k: [] for k in metric_keys}
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        m = compute_binary_metrics(y_true[idx], y_pred[idx], y_score[idx])
        for k in metrics.keys():
            v = float(m.get(k, float("nan")))
            metrics[k].append(v)

    ci: Dict[str, Tuple[float, float]] = {}
    for k, arr in metrics.items():
        a = np.asarray(arr, dtype=float)
        a = a[np.isfinite(a)]
        if a.size < 50:
            ci[k] = (float("nan"), float("nan"))
        else:
            ci[k] = (float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975)))
    return ci


def _permute_labels_with_seed(y_in: np.ndarray, groups: Optional[np.ndarray], seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    y_arr = np.asarray(y_in).astype(int).reshape(-1)
    g = None if groups is None else np.asarray(groups).astype(object)

    if _is_group_aware(g):
        df_map = pd.DataFrame({"g": g, "y": y_arr})
        y_g = df_map.groupby("g", sort=False)["y"].first().values
        perm = rng.permutation(len(y_g))
        y_g_perm = y_g[perm]
        gids = df_map.groupby("g", sort=False).size().index.values
        g_to_i = {gid: i for i, gid in enumerate(gids)}
        return np.array([y_g_perm[g_to_i[gid]] for gid in g], dtype=int)

    return rng.permutation(y_arr).astype(int)


def fit_best_pipeline_on_full_data(
    *,
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    pipe_template: Any,
    param_list: List[Dict[str, Any]],
    cfg: CVConfig,
    search_cfg: SearchConfig,
    primary_metric: str,
    threshold_mode: str,
    metric_level: str,
    group_score_agg: str,
) -> Any:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int).reshape(-1)
    g = None if groups is None else np.asarray(groups).astype(object)

    inner_cv = make_inner_cv(y, g, seed=int(cfg.seed) + 777, n_splits=int(cfg.inner_splits))
    best_est, _ = fit_with_search(
        pipe_template=clone(pipe_template),
        search_cfg=search_cfg,
        param_list=param_list,
        inner_cv=inner_cv,
        X=X,
        y=y,
        groups=g,
        primary_metric=primary_metric,
        threshold_mode=threshold_mode,
        metric_level=metric_level,
        group_score_agg=group_score_agg,
        verbose=0,
        model_tag="full_data_refit",
    )
    return best_est


def run_shap_analysis(best_est: Any, X: np.ndarray, feature_names: List[str], out_dir: str, seed: int) -> None:
    ensure_dir(out_dir)

    if not _HAS_SHAP:
        with open(os.path.join(out_dir, "shap_not_installed.txt"), "w", encoding="utf-8") as f:
            f.write("shap is not installed or could not be imported in this environment. Fallback XAI should be used.\n")
        return

    rng = np.random.default_rng(int(seed))

    fn = feature_names.copy()
    Xt = np.asarray(X, dtype=float)

    try:
        for step_name, step_obj in best_est.steps[:-1]:
            if step_name == "sampler" or step_obj in (None, "passthrough"):
                continue
            if step_name == "selector":
                mask = _selection_mask(step_obj, len(fn))
                fn = [name for name, keep in zip(fn, mask, strict=True) if keep]
            Xt = step_obj.transform(Xt)
    except Exception as e:
        with open(os.path.join(out_dir, "shap_transform_error.txt"), "w", encoding="utf-8") as f:
            f.write(type(e).__name__)
        raise RuntimeError("SHAP transformation failed.") from e

    n_bg = min(50, Xt.shape[0])
    n_ex = min(200, Xt.shape[0])
    bg_idx = rng.choice(Xt.shape[0], size=n_bg, replace=False)
    ex_idx = rng.choice(Xt.shape[0], size=n_ex, replace=False)
    X_bg = Xt[bg_idx]
    X_ex = Xt[ex_idx]

    clf = best_est.named_steps.get("clf", best_est)

    try:
        if hasattr(clf, "feature_importances_"):
            explainer = shap.TreeExplainer(clf)
            shap_values = explainer.shap_values(X_ex)
        elif hasattr(clf, "coef_"):
            try:
                explainer = shap.LinearExplainer(clf, X_bg)
                shap_values = explainer.shap_values(X_ex)
            except Exception:
                explainer = shap.Explainer(clf, X_bg)
                shap_values = explainer(X_ex)
        else:
            if hasattr(clf, "predict_proba"):
                f = lambda z: clf.predict_proba(z)[:, 1]
            elif hasattr(clf, "decision_function"):
                f = lambda z: _sigmoid(clf.decision_function(z).reshape(-1))
            else:
                f = lambda z: clf.predict(z).astype(float)
            explainer = shap.KernelExplainer(f, X_bg)
            shap_values = explainer.shap_values(X_ex, nsamples=200)

        if isinstance(shap_values, list):
            shap_arr = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0])
        else:
            shap_arr = np.asarray(getattr(shap_values, "values", shap_values))
            if shap_arr.ndim == 3:
                if shap_arr.shape[:2] == (X_ex.shape[0], len(fn)):
                    shap_arr = shap_arr[:, :, 1 if shap_arr.shape[2] > 1 else 0]
                elif shap_arr.shape[1:] == (X_ex.shape[0], len(fn)):
                    shap_arr = shap_arr[1 if shap_arr.shape[0] > 1 else 0]
        if shap_arr.shape != (len(X_ex), len(fn)) or not np.isfinite(shap_arr).all():
            raise ValueError("SHAP dimensions or values are invalid.")
        mean_abs = np.mean(np.abs(shap_arr), axis=0).reshape(-1)
        out = pd.DataFrame({"feature": fn, "mean_abs_shap": mean_abs}).sort_values("mean_abs_shap", ascending=False)
        save_dataframe_xlsx(out, os.path.join(out_dir, "shap_mean_abs.xlsx"), index=False)

        fig = plt.figure(figsize=(6.0, 4.0))
        top = out.head(30).iloc[::-1]
        plt.barh(np.arange(len(top)), top["mean_abs_shap"].values)
        plt.yticks(np.arange(len(top)), top["feature"].values)
        plt.xlabel("mean(|SHAP|)")
        plt.title("Top SHAP features")
        plt.tight_layout()
        save_figure(fig, os.path.join(out_dir, "shap_bar"), FigConfig(formats=("png",), dpi=300))
        plt.close(fig)
    except Exception as e:
        with open(os.path.join(out_dir, "shap_error.txt"), "w", encoding="utf-8") as f:
            f.write(type(e).__name__)
        raise RuntimeError("SHAP estimation failed.") from e


def run_xai_fallback(best_est: Any, X: np.ndarray, y: np.ndarray, feature_names: List[str], out_dir: str, seed: int, scoring: str) -> None:
    ensure_dir(out_dir)
    fn = feature_names.copy()

    steps = getattr(best_est, "named_steps", {})
    mask = _selection_mask(steps.get("selector"), len(fn))
    fn = [name for name, keep in zip(fn, mask, strict=True) if keep]

    clf = steps.get("clf", best_est)

    rows = []
    if hasattr(clf, "coef_"):
        coef = np.asarray(clf.coef_)
        imp = np.abs(coef.ravel()) if coef.ndim == 1 else np.mean(np.abs(coef), axis=0)
        for f, v in zip(fn, imp.tolist(), strict=True):
            rows.append({"feature": str(f), "importance": float(v), "method": "abs_coef"})
    elif hasattr(clf, "feature_importances_"):
        imp = np.asarray(clf.feature_importances_)
        for f, v in zip(fn, imp.tolist(), strict=True):
            rows.append({"feature": str(f), "importance": float(v), "method": "feature_importances"})

    if rows:
        save_dataframe_xlsx(pd.DataFrame(rows).sort_values("importance", ascending=False), os.path.join(out_dir, "xai_native_importance.xlsx"), index=False)

    try:
        from sklearn.inspection import permutation_importance
        perm = permutation_importance(
            best_est, X, y,
            scoring=scoring,
            n_repeats=20,
            random_state=int(seed),
            n_jobs=-1,
        )
        out = pd.DataFrame({"feature": feature_names, "perm_mean": perm.importances_mean, "perm_std": perm.importances_std})
        out = out.sort_values("perm_mean", ascending=False)
        save_dataframe_xlsx(out, os.path.join(out_dir, "xai_permutation_importance.xlsx"), index=False)
    except Exception as e:
        with open(os.path.join(out_dir, "xai_permutation_importance_error.txt"), "w", encoding="utf-8") as f:
            f.write(type(e).__name__)


def is_group_aware(groups: Optional[np.ndarray]) -> bool:
    return _is_group_aware(groups)


def split_reference_labels(y: np.ndarray, groups: Optional[np.ndarray]) -> np.ndarray:
    return _split_reference_labels(y, groups)


def compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    """Compute binary classification metrics, returning NaN for undefined quantities.
    Includes both 'auc' and 'roc_auc' keys in the output dictionary."""
    y_true = np.asarray(y_true).astype(int).reshape(-1)
    y_pred = np.asarray(y_pred).astype(int).reshape(-1)
    y_score = np.asarray(y_score, dtype=float).reshape(-1)

    if y_true.size == 0:
        metrics = {
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "precision": float("nan"),
            "sensitivity": float("nan"),
            "specificity": float("nan"),
            "f1": float("nan"),
            "auc": float("nan"),
        }
        metrics["roc_auc"] = metrics["auc"]
        return metrics

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    accuracy = float((tp + tn) / max(1, (tp + tn + fp + fn)))
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    balanced_accuracy = float((sensitivity + specificity) / 2.0) if (np.isfinite(sensitivity) and np.isfinite(specificity)) else float("nan")
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
    f1 = float((2.0 * tp) / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else float("nan")
    try:
        auc = float(roc_auc_score(y_true, y_score))
    except Exception:
        auc = float("nan")

    metrics = {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1,
        "auc": auc,
    }
    metrics["roc_auc"] = metrics["auc"]
    return metrics


def build_evaluation_summary_row(
    *,
    identifier_fields: Dict[str, Any],
    fold_df: pd.DataFrame,
    res: Dict[str, Any],
    primary_metric: str,
    threshold_mode: str,
    metric_level: str,
    group_score_agg: str,
    n_boot: int,
    seed: int,
) -> Dict[str, Any]:
    fold_df = fold_df.copy()
    ci = bootstrap_ci(res["y_unit"], res["oof_pred"], res["oof_score"], n_boot=int(n_boot), seed=int(seed))
    pooled = compute_binary_metrics(res["y_unit"], res["oof_pred"], res["oof_score"])

    def _mean(col: str) -> float:
        if col not in fold_df.columns:
            return float("nan")
        values = fold_df[col].astype(float).values
        values = values[np.isfinite(values)]
        if values.size == 0:
            return float("nan")
        return float(np.mean(values))

    def _sd(col: str) -> float:
        if col not in fold_df.columns:
            return float("nan")
        values = fold_df[col].astype(float).values
        values = values[np.isfinite(values)]
        return float(np.std(values, ddof=1)) if values.size > 1 else float("nan")

    row: Dict[str, Any] = {}
    row.update(identifier_fields)
    row.update(
        {
            "primary_metric": str(primary_metric),
            "threshold_mode": str(threshold_mode),
            "group_score_agg": str(group_score_agg),
            "metric_level": str(metric_level),
            "n_outer_folds": int(len(fold_df)),
            "n_units_total": int(len(res["y_unit"])),
            "n_pos_total": int(np.sum(np.asarray(res["y_unit"]).astype(int) == 1)),
            "n_neg_total": int(np.sum(np.asarray(res["y_unit"]).astype(int) == 0)),
            "mean_selected_features": float(np.nanmean(fold_df["n_selected_features"].astype(float).values)) if "n_selected_features" in fold_df.columns else float("nan"),
            "top_selector": (fold_df["best_selector"].value_counts().idxmax() if "best_selector" in fold_df.columns and len(fold_df) > 0 else "NA"),
            "top_sampler": (fold_df["best_sampler"].value_counts().idxmax() if "best_sampler" in fold_df.columns and len(fold_df) > 0 else "NA"),
        }
    )

    metric_map = [
        ("auc", "auc"),
        ("accuracy", "accuracy"),
        ("balanced_accuracy", "balanced_accuracy"),
        ("sensitivity", "sensitivity"),
        ("specificity", "specificity"),
        ("precision", "precision"),
        ("f1", "f1"),
    ]
    for fold_metric, out_metric in metric_map:
        row[f"mean_{out_metric}"] = _mean(fold_metric)
        row[f"sd_{out_metric}"] = _sd(fold_metric)
        row[f"pooled_{out_metric}"] = float(pooled.get(out_metric, float("nan")))
        row[f"ci_{out_metric}_low"] = float(ci.get(out_metric, (float("nan"), float("nan")))[0])
        row[f"ci_{out_metric}_high"] = float(ci.get(out_metric, (float("nan"), float("nan")))[1])

    row["mean_roc_auc"] = row["mean_auc"]
    row["sd_roc_auc"] = row["sd_auc"]
    row["pooled_roc_auc"] = row["pooled_auc"]
    row["ci_roc_auc_low"] = row["ci_auc_low"]
    row["ci_roc_auc_high"] = row["ci_auc_high"]
    return row


def _normalize_permutation_stat_name(stat: str) -> str:
    key = str(stat).lower().strip()
    mapping = {
        "auc": "pooled_auc",
        "roc_auc": "pooled_auc",
        "pooled_auc": "pooled_auc",
        "accuracy": "pooled_accuracy",
        "pooled_accuracy": "pooled_accuracy",
        "balanced_accuracy": "pooled_balanced_accuracy",
        "bacc": "pooled_balanced_accuracy",
        "bal_acc": "pooled_balanced_accuracy",
        "pooled_balanced_accuracy": "pooled_balanced_accuracy",
        "mean_auc": "mean_auc",
        "mean_roc_auc": "mean_auc",
        "mean_accuracy": "mean_accuracy",
        "mean_balanced_accuracy": "mean_balanced_accuracy",
        "sensitivity": "pooled_sensitivity",
        "specificity": "pooled_specificity",
        "precision": "pooled_precision",
        "f1": "pooled_f1",
    }
    return mapping.get(key, str(stat).strip())


def _run_full_permutation_worker(
    *,
    perm_idx: int,
    perm_seed: int,
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    feature_names: List[str],
    cfg: CVConfig,
    search_cfg: SearchConfig,
    pipe_template: Any,
    param_list: List[Dict[str, Any]],
    metric_level: str,
    threshold_mode: str,
    primary_metric: str,
    group_score_agg: str,
    n_boot: int,
) -> Dict[str, Any]:
    y_perm = _permute_labels_with_seed(y, groups, seed=int(perm_seed))
    perm_outer_splits = make_outer_splits(X, y_perm, groups, cfg)
    res = nested_cv_evaluate(
        X=X,
        y=y_perm,
        groups=groups,
        feature_names=feature_names,
        cfg=cfg,
        search_cfg=search_cfg,
        pipe_template=pipe_template,
        param_list=param_list,
        primary_metric=primary_metric,
        threshold_mode=threshold_mode,
        metric_level=metric_level,
        outer_splits=perm_outer_splits,
        model_tag=f"perm_{perm_idx}",
        verbose=0,
        n_jobs_inner=search_cfg.n_jobs,
        group_score_agg=group_score_agg,
    )
    row = build_evaluation_summary_row(
        identifier_fields={"analysis": "permutation", "perm": int(perm_idx)},
        fold_df=res["fold_metrics_df"],
        res=res,
        primary_metric=primary_metric,
        threshold_mode=threshold_mode,
        metric_level=metric_level,
        group_score_agg=group_score_agg,
        n_boot=0,
        seed=int(perm_seed),
    )
    fold_df = res["fold_metrics_df"].copy()
    fold_df.insert(0, "analysis", "permutation")
    fold_df.insert(1, "perm", int(perm_idx))
    return {"perm": int(perm_idx), "row": row, "fold_df": fold_df}


def _adjust_candidate_tests(summary: pd.DataFrame, count: int) -> None:
    """Bound multiplicity across the screened candidates for each prespecified metric."""
    summary["screened_candidates"] = count
    for column in list(summary):
        if column.startswith("p_value_one_sided_"):
            summary["bonferroni_" + column] = (summary[column] * count).clip(upper=1.0)


def permutation_test(
    *,
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    feature_names: List[str],
    cfg: CVConfig,
    search_cfg: SearchConfig,
    pipe_template: Any,
    param_list: List[Dict[str, Any]],
    metric_level: str,
    threshold_mode: str,
    primary_metric: str,
    outer_splits: List[Tuple[np.ndarray, np.ndarray]],
    n_permutations: int,
    seed: int,
    stats: List[str],
    verbose: int = 0,
    group_score_agg: str = "mean",
    n_boot: int = 2000,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Execute full-retraining nested-CV permutation inference.

    Outcome labels are permuted and the entire nested cross-validation procedure
    (preprocessing, selection, resampling, and tuning) is re-estimated per replicate.
    """
    X = np.asarray(X, dtype=float)
    if np.ndim(y) != 1 or not np.isin(y, [0, 1]).all():
        raise ValueError("Permutation testing requires exact binary labels.")
    if n_permutations < 1:
        raise ValueError("At least one permutation is required.")
    y = np.asarray(y, dtype=int).reshape(-1)
    groups_arr = None if groups is None else np.asarray(groups).astype(object)
    stats = [str(s).strip() for s in stats if str(s).strip()]
    if not stats:
        stats = ["pooled_auc"]

    full_search_cfg = SearchConfig(
        method=search_cfg.method,
        n_iter=search_cfg.n_iter,
        scoring=search_cfg.scoring,
        threshold_mode=search_cfg.threshold_mode,
        n_jobs=1,
        random_state=search_cfg.random_state,
        error_score=search_cfg.error_score,
        metric_level=search_cfg.metric_level,
        group_score_agg=search_cfg.group_score_agg,
    )

    obs_res = nested_cv_evaluate(
        X=X,
        y=y,
        groups=groups_arr,
        feature_names=feature_names,
        cfg=cfg,
        search_cfg=full_search_cfg,
        pipe_template=pipe_template,
        param_list=param_list,
        primary_metric=primary_metric,
        threshold_mode=threshold_mode,
        metric_level=metric_level,
        outer_splits=outer_splits,
        model_tag="observed",
        verbose=verbose,
        n_jobs_inner=full_search_cfg.n_jobs,
        group_score_agg=group_score_agg,
    )
    observed_row = build_evaluation_summary_row(
        identifier_fields={"analysis": "observed", "perm": -1},
        fold_df=obs_res["fold_metrics_df"],
        res=obs_res,
        primary_metric=primary_metric,
        threshold_mode=threshold_mode,
        metric_level=metric_level,
        group_score_agg=group_score_agg,
        n_boot=int(n_boot),
        seed=int(seed),
    )
    obs_fold_df = obs_res["fold_metrics_df"].copy()
    obs_fold_df.insert(0, "analysis", "observed")
    obs_fold_df.insert(1, "perm", -1)

    perm_workers = _resolved_n_jobs(search_cfg.n_jobs, n_tasks=max(1, int(n_permutations)))
    rng = np.random.default_rng(int(seed))
    perm_seeds = [int(s) for s in rng.integers(0, np.iinfo(np.int32).max, size=max(0, int(n_permutations)))]

    if perm_workers > 1 and int(n_permutations) > 1:
        perm_results = Parallel(n_jobs=perm_workers, prefer="processes")(
            delayed(_run_full_permutation_worker)(
                perm_idx=int(p),
                perm_seed=int(perm_seeds[p]),
                X=X,
                y=y,
                groups=groups_arr,
                feature_names=feature_names,
                cfg=cfg,
                search_cfg=full_search_cfg,
                pipe_template=pipe_template,
                param_list=param_list,
                metric_level=metric_level,
                threshold_mode=threshold_mode,
                primary_metric=primary_metric,
                group_score_agg=group_score_agg,
                n_boot=int(n_boot),
            )
            for p in range(int(n_permutations))
        )
    else:
        perm_results = []
        for p in range(int(n_permutations)):
            perm_results.append(
                _run_full_permutation_worker(
                    perm_idx=int(p),
                    perm_seed=int(perm_seeds[p]),
                    X=X,
                    y=y,
                    groups=groups_arr,
                    feature_names=feature_names,
                    cfg=cfg,
                    search_cfg=full_search_cfg,
                    pipe_template=pipe_template,
                    param_list=param_list,
                    metric_level=metric_level,
                    threshold_mode=threshold_mode,
                    primary_metric=primary_metric,
                    group_score_agg=group_score_agg,
                    n_boot=int(n_boot),
                )
            )
            if verbose >= 1 and (p + 1) % max(1, int(max(1, n_permutations) // 10)) == 0:
                print(f"[Permutation/full] {p+1}/{n_permutations} done")

    perm_results = sorted(perm_results, key=lambda d: int(d["perm"]))
    dist_df = pd.DataFrame([d["row"] for d in perm_results])

    summary_row = dict(observed_row)
    summary_row["n_permutations"] = int(n_permutations)
    summary_row["parallel_workers"] = int(perm_workers)
    summary_row["permutation_strategy"] = "full"
    summary_row["permutation_hyperparameter_scope"] = "refit_per_permutation"
    summary_row["permutation_p_value_note"] = "conditional_on_evaluated_model_family"

    for stat in stats:
        stat_col = _normalize_permutation_stat_name(stat)
        obs_v = float(summary_row.get(stat_col, float("nan")))
        perm_v = dist_df[stat_col].astype(float).values if stat_col in dist_df.columns else np.array([])
        perm_v = perm_v[np.isfinite(perm_v)]
        if not np.isfinite(obs_v) or not perm_v.size or perm_v.size != n_permutations:
            raise ValueError(f"Incomplete permutation statistics for {stat_col}.")
        else:
            pval = float((np.sum(perm_v >= obs_v) + 1) / (perm_v.size + 1))
        summary_row[f"p_value_one_sided_{stat_col}"] = pval
        summary_row[f"n_perm_{stat_col}"] = int(perm_v.size)

    summary_df = pd.DataFrame([summary_row])
    fold_rows = [obs_fold_df] + [d["fold_df"] for d in perm_results]
    if fold_rows:
        summary_df.attrs["permutation_fold_metrics_all"] = pd.concat(fold_rows, ignore_index=True)
    return summary_df, dist_df


def prepare_dataset(data_cfg: DataConfig, *, random_state: int, metric_level: str = "auto") -> Dict[str, Any]:
    df = read_table(data_cfg.input_path, sheet_name=data_cfg.sheet_name)

    id_col = resolve_column(df, data_cfg.id_col, candidates=COMMON_ID_CANDIDATES, required=False)
    label_col = resolve_column(df, data_cfg.label_col, candidates=COMMON_LABEL_CANDIDATES, required=True)
    group_col = resolve_column(df, data_cfg.group_col, candidates=(), required=False)
    if group_col is None:
        group_col = id_col

    _check_identifiers(df, id_col, group_col, label_col)
    predictors, _ = select_feature_columns(
        df, id_col=id_col, label_col=label_col, group_col=group_col,
        include_regex=data_cfg.include_regex, exclude_regex=data_cfg.exclude_regex,
        protected_features=data_cfg.protected_features,
    )
    df[predictors] = _validate_features(df, predictors)
    df = df[list(dict.fromkeys([c for c in (id_col, group_col, label_col) if c] + predictors))].copy()
    df = apply_repeated_measure_strategy(
        df,
        group_col=group_col,
        label_col=label_col,
        id_col=id_col,
        strategy=data_cfg.repeated_measure_strategy,
        random_state=int(random_state),
    )

    y, label_mapping = map_binary_labels(
        df[label_col],
        positive_labels=data_cfg.positive_labels,
        negative_labels=data_cfg.negative_labels,
    )
    feature_names, protected_indices = select_feature_columns(
        df,
        id_col=id_col,
        label_col=label_col,
        group_col=group_col,
        include_regex=data_cfg.include_regex,
        exclude_regex=data_cfg.exclude_regex,
        protected_features=data_cfg.protected_features,
    )
    X = df[feature_names].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if np.isnan(X).all():
        raise ValueError("All selected feature values are missing after numeric coercion.")

    groups = df[group_col].astype(str).to_numpy(dtype=object) if group_col is not None else None
    metric_level_eff = str(metric_level).lower().strip()
    if metric_level_eff == "auto":
        metric_level_eff = "group" if _is_group_aware(groups) else "row"
    if metric_level_eff not in {"row", "group"}:
        raise ValueError("metric_level must be one of: auto, row, group")

    class_counts = np.bincount(y.astype(int), minlength=2)
    group_class_counts = None
    if _is_group_aware(groups):
        y_groups = pd.DataFrame({"group": np.asarray(groups).astype(object), "label": y}).groupby("group", sort=False)["label"].first().to_numpy(dtype=int)
        group_counts = np.bincount(y_groups.astype(int), minlength=2)
        group_class_counts = {"negative": int(group_counts[0]), "positive": int(group_counts[1])}

    dataset_profile = {
        "input_format": Path(data_cfg.input_path).suffix,
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "n_features": int(len(feature_names)),
        "feature_preview": list(feature_names[:10]),
        "id_col": id_col,
        "label_col": label_col,
        "group_col": group_col,
        "metric_level": metric_level_eff,
        "protected_features": list(data_cfg.protected_features),
        "protected_feature_indices": list(protected_indices),
        "repeated_measure_strategy": data_cfg.repeated_measure_strategy,
        "label_mapping": label_mapping,
        "class_counts": {"negative": int(class_counts[0]), "positive": int(class_counts[1])},
        "group_class_counts": group_class_counts,
        "has_group_duplicates": bool(_is_group_aware(groups)),
    }

    return {
        "dataframe": df,
        "X": X,
        "y": y.astype(int),
        "groups": groups,
        "feature_names": feature_names,
        "protected_indices": protected_indices,
        "metric_level": metric_level_eff,
        "dataset_profile": dataset_profile,
        "class_display_names": infer_class_display_names(label_mapping),
    }


def build_outer_split_manifest(
    *,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    outer_splits: List[Tuple[np.ndarray, np.ndarray]],
    metric_level: str,
    outer_splits_per_repeat: int,
) -> pd.DataFrame:
    rows = []
    y = np.asarray(y).astype(int).reshape(-1)
    groups_arr = None if groups is None else np.asarray(groups).astype(object)
    for i, (_, te) in enumerate(outer_splits):
        rep_i = int(i // max(1, int(outer_splits_per_repeat)))
        fold_i = int(i % max(1, int(outer_splits_per_repeat)))
        if metric_level == "group" and groups_arr is not None and _is_group_aware(groups_arr):
            units = pd.Series(groups_arr[te]).unique()
            y_map = pd.DataFrame({"g": groups_arr, "y": y}).groupby("g", sort=False)["y"].first()
            y_units = y_map.loc[units].values.astype(int)
            rows.append({
                "split_index": int(i),
                "repeat": rep_i,
                "fold_within_repeat": fold_i,
                "fold": int(i),
                "n_test_units": int(len(units)),
                "n_test_positive": int(np.sum(y_units == 1)),
                "n_test_negative": int(np.sum(y_units == 0)),
                "test_unit_ids": ";".join([str(u) for u in units]),
            })
        else:
            y_te = y[te]
            # Match the run-local unit IDs used in the OOF prediction table.
            if groups_arr is not None and not _is_group_aware(groups_arr):
                test_ids = [str(x) for x in groups_arr[te]]
            else:
                test_ids = [str(x) for x in te]
            rows.append({
                "split_index": int(i),
                "repeat": rep_i,
                "fold_within_repeat": fold_i,
                "fold": int(i),
                "n_test_units": int(len(te)),
                "n_test_positive": int(np.sum(y_te == 1)),
                "n_test_negative": int(np.sum(y_te == 0)),
                "test_unit_ids": ";".join(test_ids),
            })
    return pd.DataFrame(rows)


def compute_effect_size_vs_chance(fold_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Nadeau-Bengio corrected resampled one-sample t-statistics comparing AUC and balanced accuracy against 0.5."""
    rows: List[Dict[str, Any]] = []
    if "fold_within_repeat" not in fold_df or fold_df["fold_within_repeat"].nunique() < 2:
        raise ValueError("The within-repeat fold index is required for the variance correction.")
    k_folds = int(fold_df["fold_within_repeat"].nunique())
    test_train_ratio = 1.0 / max(1, k_folds - 1)
    for model in sorted(fold_df["model"].astype(str).unique().tolist()):
        sub = fold_df.loc[fold_df["model"].astype(str) == model].copy()
        for metric, chance in [("auc", 0.5), ("balanced_accuracy", 0.5)]:
            if metric not in sub.columns:
                continue
            vals = sub[metric].astype(float).values
            vals = vals[np.isfinite(vals)]
            n = int(vals.size)
            if n == 0:
                rows.append({
                    "model": model,
                    "metric": metric,
                    "chance_level": chance,
                    "n_folds": 0,
                    "mean_metric": float("nan"),
                    "mean_diff": float("nan"),
                    "sd_diff": float("nan"),
                    "cohen_d": float("nan"),
                    "t_statistic": float("nan"),
                    "p_value_two_sided": float("nan"),
                })
                continue
            diff = vals - float(chance)
            mean_diff = float(np.mean(diff))
            sd_diff = float(np.std(diff, ddof=1)) if n > 1 else float("nan")
            if n < 2:
                cohen_d = float("nan")
            elif sd_diff > 1e-12:
                cohen_d = float(mean_diff / sd_diff)
            elif mean_diff > 0:
                cohen_d = float("inf")
            elif mean_diff < 0:
                cohen_d = float("-inf")
            else:
                cohen_d = float("nan")
            if HAS_STUDENT_T and student_t is not None and n > 1 and sd_diff > 1e-12:
                se_corr = math.sqrt((1.0 / n + test_train_ratio) * (sd_diff ** 2))
                t_stat = float(mean_diff / se_corr) if se_corr > 0 else float("nan")
                p_val = float(2.0 * student_t.sf(abs(t_stat), df=n - 1)) if np.isfinite(t_stat) else float("nan")
            else:
                t_stat = float("nan")
                p_val = float("nan")
            rows.append({
                "model": model,
                "metric": metric,
                "chance_level": chance,
                "n_folds": n,
                "mean_metric": float(np.mean(vals)),
                "mean_diff": mean_diff,
                "sd_diff": sd_diff,
                "cohen_d": cohen_d,
                "t_statistic": t_stat,
                "p_value_two_sided": p_val,
            })
    return pd.DataFrame(rows)


def compute_model_comparison_stats(fold_df: pd.DataFrame, *, primary_metric: str, best_model: Optional[str] = None) -> pd.DataFrame:
    """
    Pairwise fold-wise model comparison statistics using Nadeau-Bengio resampled variance correction.
    Models are aligned by split_index so that each comparison uses matched outer folds.
    """
    if "split_index" not in fold_df.columns or "model" not in fold_df.columns:
        return pd.DataFrame()

    if "fold_within_repeat" not in fold_df or fold_df["fold_within_repeat"].nunique() < 2:
        raise ValueError("The within-repeat fold index is required for the variance correction.")
    k_folds = int(fold_df["fold_within_repeat"].nunique())
    test_train_ratio = 1.0 / max(1, k_folds - 1)

    metric = "auc" if get_scorer_name(primary_metric) == "roc_auc" else "balanced_accuracy"
    wide = fold_df[["split_index", "model", metric]].copy()
    wide = wide.pivot_table(index="split_index", columns="model", values=metric, aggfunc="mean")

    model_names = [str(c) for c in wide.columns.tolist()]
    if len(model_names) < 2:
        return pd.DataFrame()

    if best_model is None or best_model not in model_names:
        best_model = str(wide.mean(axis=0, skipna=True).sort_values(ascending=False).index[0])

    rows: List[Dict[str, Any]] = []
    for other in model_names:
        if other == best_model:
            continue
        pair = wide[[best_model, other]].dropna()
        x = pair[best_model].astype(float).values
        y = pair[other].astype(float).values
        n = int(len(pair))
        if n == 0:
            continue
        diff = x - y
        mean_diff = float(np.mean(diff))
        sd_diff = float(np.std(diff, ddof=1)) if n > 1 else float("nan")
        if n < 2:
            cohen_dz = float("nan")
        elif sd_diff > 1e-12:
            cohen_dz = float(mean_diff / sd_diff)
        elif mean_diff > 0:
            cohen_dz = float("inf")
        elif mean_diff < 0:
            cohen_dz = float("-inf")
        else:
            cohen_dz = float("nan")

        if HAS_STUDENT_T and student_t is not None and n > 1 and sd_diff > 1e-12:
            se_corr = math.sqrt((1.0 / n + test_train_ratio) * (sd_diff ** 2))
            t_stat = float(mean_diff / se_corr) if se_corr > 0 else float("nan")
            p_t = float(2.0 * student_t.sf(abs(t_stat), df=n - 1)) if np.isfinite(t_stat) else float("nan")
        else:
            t_stat = float("nan")
            p_t = float("nan")

        rows.append({
            "reference_model": best_model,
            "comparison_model": other,
            "metric": metric,
            "n_paired_folds": n,
            "mean_reference": float(np.mean(x)),
            "mean_comparison": float(np.mean(y)),
            "mean_difference": mean_diff,
            "sd_difference": sd_diff,
            "cohen_dz": cohen_dz,
            "paired_t_statistic": t_stat,
            "paired_t_p_value": p_t,
        })

    return pd.DataFrame(rows)


def auto_test_combinations(
    *,
    X: np.ndarray,
    y: np.ndarray,
    groups: Optional[np.ndarray],
    feature_names: List[str],
    cfg: CVConfig,
    search_cfg: SearchConfig,
    models: Dict[str, Tuple[Any, Any]],
    selector_keys: List[str],
    sampler_keys: List[str],
    protected_indices: Optional[List[int]],
    min_minority_size: int,
    metric_level: str,
    threshold_mode: str,
    primary_metric: str,
    outer_splits: List[Tuple[np.ndarray, np.ndarray]],
    out_dir: str,
    n_boot: int,
    verbose: int = 1,
    group_score_agg: str = "mean",
) -> pd.DataFrame:
    combo_dir = ensure_dir(os.path.join(out_dir, "combo_comparisons"))
    tasks: List[Tuple[str, Any, Any, str, str]] = []

    for mname, (est, mspace0) in models.items():
        mspace = [dict(d) for d in mspace0] if isinstance(mspace0, list) else dict(mspace0)
        for sel_key in selector_keys:
            for sam_key in sampler_keys:
                tasks.append((mname, est, mspace, sel_key, sam_key))

    workers, inner_n_jobs = _outer_parallel_inner_n_jobs(search_cfg.n_jobs, len(tasks))

    def _run_combo(task: Tuple[str, Any, Any, str, str]) -> Dict[str, Any]:
        mname, est, mspace, sel_key, sam_key = task
        sel_spaces = selector_spaces_from_key(sel_key, cfg.seed, len(feature_names), protected_indices)
        sam_spaces = sampler_spaces_from_key(sam_key, cfg.seed, min_minority_size)
        tag = f"{mname}__sel-{sel_key}__sam-{sam_key}"

        per_plist = build_per_model_param_list(sel_spaces, sam_spaces, mspace)
        per_pipe = make_pipeline_template(est)
        combo_search_cfg = SearchConfig(
            method=search_cfg.method,
            n_iter=search_cfg.n_iter,
            n_jobs=int(inner_n_jobs),
            random_state=search_cfg.random_state,
            error_score=search_cfg.error_score,
        )
        res = nested_cv_evaluate(
            X=X, y=y, groups=groups, feature_names=feature_names,
            cfg=cfg, search_cfg=combo_search_cfg, pipe_template=per_pipe, param_list=per_plist,
            primary_metric=primary_metric, threshold_mode=threshold_mode, metric_level=metric_level,
            outer_splits=outer_splits, model_tag=tag, verbose=0, n_jobs_inner=combo_search_cfg.n_jobs,
            group_score_agg=group_score_agg,
        )

        fdf = res["fold_metrics_df"].copy()
        fdf.insert(0, "model_family", mname)
        fdf.insert(1, "selector_key", sel_key)
        fdf.insert(2, "sampler_key", sam_key)

        row = build_evaluation_summary_row(
            identifier_fields={
                "model": tag,
                "model_family": mname,
                "selector_key": sel_key,
                "sampler_key": sam_key,
            },
            fold_df=fdf,
            res=res,
            primary_metric=primary_metric,
            threshold_mode=threshold_mode,
            metric_level=metric_level,
            group_score_agg=group_score_agg,
            n_boot=int(n_boot),
            seed=int(cfg.seed),
        )
        return {"tag": tag, "summary_row": row, "fold_df": fdf}

    if verbose >= 1 and workers > 1 and len(tasks) > 1:
        print(f"[Combo] outer parallel workers={workers}, inner_n_jobs={inner_n_jobs}")

    if workers > 1 and len(tasks) > 1:
        results = Parallel(n_jobs=workers, prefer="processes")(
            delayed(_run_combo)(task) for task in tasks
        )
    else:
        results = []
        for task in tasks:
            if verbose >= 1:
                print(f"[Combo] {task[0]}__sel-{task[3]}__sam-{task[4]}")
            results.append(_run_combo(task))

    results = sorted(results, key=lambda d: str(d["tag"]))
    summary_df = pd.DataFrame([d["summary_row"] for d in results])
    summary_df = sort_summary_by_primary_metric(summary_df, primary_metric)
    save_dataframe_outputs(summary_df, combo_dir, "combination_summary", index=False)
    fold_rows = [d["fold_df"] for d in results]
    if fold_rows:
        save_dataframe_outputs(pd.concat(fold_rows, ignore_index=True), combo_dir, "combination_fold_metrics_all", index=False)
    return summary_df


def _build_model_search_space(
    *,
    models_registry: Dict[str, Tuple[Any, Any]],
    requested_models: Sequence[str],
    selector_mode: str,
    sampler_mode: str,
    protected_indices: Optional[List[int]],
    n_features: int,
    min_minority_size: int,
    seed: int,
) -> Tuple[Dict[str, Tuple[Any, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    models_out = {name: models_registry[name] for name in requested_models}
    if selector_mode == "auto":
        selector_spaces = build_selector_spaces(seed, n_features, protected_indices)
    else:
        selector_spaces = selector_spaces_from_key(selector_mode, seed, n_features, protected_indices)

    if sampler_mode == "auto":
        sampler_spaces = build_sampler_spaces(seed, min_minority_size)
    else:
        sampler_spaces = sampler_spaces_from_key(sampler_mode, seed, min_minority_size)
    return models_out, selector_spaces, sampler_spaces


def _subset_models_for_combo(models_registry: Dict[str, Tuple[Any, Any]], combo_models: Sequence[str]) -> Dict[str, Tuple[Any, Any]]:
    if not combo_models:
        return dict(models_registry)
    kept = normalize_model_list(combo_models)
    if set(kept) - set(models_registry):
        raise ValueError("A requested combination uses an unavailable or excluded classifier.")
    return {name: models_registry[name] for name in kept}


def run_single_seed(config: PipelineConfig, *, output_dir: str, seed: int) -> Dict[str, Any]:
    set_global_seed(seed)
    configure_matplotlib(
        FigConfig(
            formats=tuple(config.output.fig_formats),
            dpi=int(config.output.fig_dpi),
            font_family=str(config.output.fig_font_family),
            font_size=int(config.output.fig_font_size),
            transparent=False,
        )
    )

    output_path = ensure_dir(output_dir)
    cv_cfg = replace(config.cv, seed=int(seed))
    search_cfg = replace(config.search, random_state=int(seed))

    manifest = to_jsonable(config)
    manifest["data"]["input_path"] = "[local input]"
    manifest["data"]["sheet_name"] = None
    manifest["output"]["output_dir"] = "[local output]"
    save_json(manifest, output_path / "run_config.json")
    save_json(env_versions(), output_path / "environment_versions.json")

    prepared = prepare_dataset(config.data, random_state=int(seed), metric_level=search_cfg.metric_level)
    X = np.asarray(prepared["X"], dtype=float)
    y = np.asarray(prepared["y"], dtype=int)
    groups = prepared["groups"]
    feature_names = list(prepared["feature_names"])
    protected_indices = list(prepared["protected_indices"])
    metric_level = str(prepared["metric_level"])
    class_display_names = list(prepared["class_display_names"])

    cv_eff = compute_effective_cv_config(y=y, groups=groups, cfg=cv_cfg)
    outer_splits = make_outer_splits(X, y, groups, cv_eff)
    safe_minority_train_rows_est = estimate_safe_inner_train_minority_rows(y=y, cfg=cv_eff)
    safe_minority_train_rows = compute_min_inner_train_minority_rows(y=y, groups=groups, cfg=cv_eff, outer_splits=outer_splits)
    safe_minority_train_rows_for_samplers = int(safe_minority_train_rows)
    safe_minority_train_rows_threshold = None
    if get_scorer_name(search_cfg.scoring) == "balanced_accuracy" and str(search_cfg.threshold_mode).lower().strip() == "youden":
        safe_minority_train_rows_threshold = compute_min_threshold_tuning_train_minority_rows(
            y=y,
            groups=groups,
            cfg=cv_eff,
            outer_splits=outer_splits,
        )
        safe_minority_train_rows_for_samplers = min(
            safe_minority_train_rows_for_samplers,
            int(safe_minority_train_rows_threshold),
        )

    profile = dict(prepared["dataset_profile"])
    profile["effective_cv"] = to_jsonable(cv_eff)
    profile["safe_minority_train_rows_estimated"] = int(safe_minority_train_rows_est)
    profile["safe_minority_train_rows_exact_inner"] = int(safe_minority_train_rows)
    profile["safe_minority_train_rows_for_samplers"] = int(safe_minority_train_rows_for_samplers)
    profile["safe_minority_train_rows_threshold_tuning"] = (
        int(safe_minority_train_rows_threshold) if safe_minority_train_rows_threshold is not None else None
    )
    save_json(profile, output_path / "dataset_profile.json")

    models_registry = build_candidate_models(cv_eff.seed, enable_xgboost=bool(config.enable_xgboost), search_method=search_cfg.method)
    requested_models = normalize_model_list(config.models or DEFAULT_MODELS)
    missing_models = sorted(set(requested_models) - set(models_registry.keys()))
    if missing_models:
        raise ValueError("Unknown or unavailable model requested.")
    if not requested_models:
        raise ValueError("No runnable models remain after filtering unavailable or unknown model names.")

    models_registry, selector_spaces, sampler_spaces = _build_model_search_space(
        models_registry=models_registry,
        requested_models=requested_models,
        selector_mode=str(config.selector),
        sampler_mode=str(config.sampler),
        protected_indices=protected_indices,
        n_features=len(feature_names),
        min_minority_size=safe_minority_train_rows_for_samplers,
        seed=cv_eff.seed,
    )

    outer_splits = make_outer_splits(X, y, groups, cv_eff)
    manifest_df = build_outer_split_manifest(y=y, groups=groups, outer_splits=outer_splits, metric_level=metric_level, outer_splits_per_repeat=cv_eff.outer_splits)
    save_dataframe(manifest_df, output_path / "outer_split_manifest.xlsx", index=False)

    if config.auto_test_combinations:
        combo_models = _subset_models_for_combo(models_registry, config.combo_models)
        combo_selectors = list(config.combo_selectors) if config.combo_selectors else list(SELECTOR_KEYS)
        combo_samplers = list(config.combo_samplers) if config.combo_samplers else list(SAMPLER_KEYS)
        combo_summary = auto_test_combinations(
            X=X,
            y=y,
            groups=groups,
            feature_names=feature_names,
            cfg=cv_eff,
            search_cfg=search_cfg,
            models=combo_models,
            selector_keys=combo_selectors,
            sampler_keys=combo_samplers,
            protected_indices=protected_indices,
            min_minority_size=safe_minority_train_rows_for_samplers,
            metric_level=metric_level,
            threshold_mode=search_cfg.threshold_mode,
            primary_metric=search_cfg.scoring,
            outer_splits=outer_splits,
            out_dir=str(output_path),
            n_boot=int(config.n_boot),
            verbose=max(0, int(config.verbose) - 1),
            group_score_agg=search_cfg.group_score_agg,
        )

        # Refit the leading fixed combination for all subsequent analyses.
        winner = combo_summary.iloc[0]
        family = str(winner["model_family"])
        config = replace(config, selector=str(winner["selector_key"]), sampler=str(winner["sampler_key"]))
        models_registry, selector_spaces, sampler_spaces = _build_model_search_space(
            models_registry=models_registry, requested_models=[family],
            selector_mode=config.selector, sampler_mode=config.sampler,
            protected_indices=protected_indices, n_features=len(feature_names),
            min_minority_size=safe_minority_train_rows_for_samplers, seed=cv_eff.seed,
        )
        save_json(winner.to_dict(), output_path / "selected_combination.json")

    summary_rows: List[Dict[str, Any]] = []
    fold_frames: List[pd.DataFrame] = []
    feature_frames: List[pd.DataFrame] = []
    selector_frames: List[pd.DataFrame] = []
    sampler_frames: List[pd.DataFrame] = []
    results_by_model: Dict[str, Dict[str, Any]] = {}
    model_param_spaces: Dict[str, Tuple[Any, List[Dict[str, Any]]]] = {}

    for model_name, (estimator, model_space_0) in models_registry.items():
        model_space = [dict(d) for d in model_space_0] if isinstance(model_space_0, list) else dict(model_space_0)
        param_list = build_per_model_param_list(selector_spaces, sampler_spaces, model_space)
        pipe_template = make_pipeline_template(estimator)
        model_param_spaces[model_name] = (pipe_template, param_list)

        if int(config.verbose) >= 1:
            print(f"[Model] {model_name}")

        res = nested_cv_evaluate(
            X=X,
            y=y,
            groups=groups,
            feature_names=feature_names,
            cfg=cv_eff,
            search_cfg=search_cfg,
            pipe_template=pipe_template,
            param_list=param_list,
            primary_metric=search_cfg.scoring,
            threshold_mode=search_cfg.threshold_mode,
            metric_level=metric_level,
            outer_splits=outer_splits,
            model_tag=model_name,
            verbose=max(0, int(config.verbose) - 1),
            n_jobs_inner=search_cfg.n_jobs,
            group_score_agg=search_cfg.group_score_agg,
        )
        results_by_model[model_name] = res

        fdf = res["fold_metrics_df"].copy()
        if "roc_auc" not in fdf.columns and "auc" in fdf.columns:
            fdf["roc_auc"] = fdf["auc"].astype(float)
        fold_frames.append(fdf)
        feature_frames.append(res["feature_freq_df"].assign(model=model_name))
        selector_frames.append(res["selector_counts_df"].assign(model=model_name))
        sampler_frames.append(res["sampler_counts_df"].assign(model=model_name))

        summary_rows.append(
            build_evaluation_summary_row(
                identifier_fields={"model": model_name},
                fold_df=fdf,
                res=res,
                primary_metric=search_cfg.scoring,
                threshold_mode=search_cfg.threshold_mode,
                metric_level=metric_level,
                group_score_agg=search_cfg.group_score_agg,
                n_boot=int(config.n_boot),
                seed=int(seed),
            )
        )

        if config.output.save_oof_predictions:
            oof_df = pd.DataFrame(
                {
                    "unit_id": res["unit_ids"],
                    "y_true": res["y_unit"],
                    "y_score": res["oof_score"],
                    "y_pred": res["oof_pred"],
                }
            )
            save_dataframe(oof_df, output_path / f"oof_predictions_{model_name}.xlsx", index=False)

        roc_fig = plot_roc(res["y_unit"], res["oof_score"], title=f"ROC Curve: {model_name}")
        save_figure(roc_fig, str(output_path / "figures" / f"roc_{model_name}"), FigConfig(
            formats=tuple(config.output.fig_formats),
            dpi=int(config.output.fig_dpi),
            font_family=str(config.output.fig_font_family),
            font_size=int(config.output.fig_font_size),
            transparent=False,
        ))
        plt.close(roc_fig)

        export_confusion_outputs(
            y_true=res["y_unit"],
            y_pred=res["oof_pred"],
            labels=class_display_names,
            out_dir=str(output_path / "confusion_matrices"),
            model_name=model_name,
            fig_cfg=FigConfig(
                formats=tuple(config.output.fig_formats),
                dpi=int(config.output.fig_dpi),
                font_family=str(config.output.fig_font_family),
                font_size=int(config.output.fig_font_size),
                transparent=False,
            ),
        )

        try:
            perf_sel = (
                fdf.groupby("best_selector", dropna=False)
                .agg(
                    n_folds=("auc", "size"),
                    mean_auc=("auc", "mean"),
                    mean_balanced_accuracy=("balanced_accuracy", "mean"),
                    mean_accuracy=("accuracy", "mean"),
                    mean_sensitivity=("sensitivity", "mean"),
                    mean_specificity=("specificity", "mean"),
                    mean_f1=("f1", "mean"),
                )
                .reset_index()
                .sort_values("mean_auc", ascending=False)
            )
            save_dataframe(perf_sel, output_path / f"performance_by_selector_{model_name}.xlsx", index=False)

            perf_sam = (
                fdf.groupby("best_sampler", dropna=False)
                .agg(
                    n_folds=("auc", "size"),
                    mean_auc=("auc", "mean"),
                    mean_balanced_accuracy=("balanced_accuracy", "mean"),
                    mean_accuracy=("accuracy", "mean"),
                    mean_sensitivity=("sensitivity", "mean"),
                    mean_specificity=("specificity", "mean"),
                    mean_f1=("f1", "mean"),
                )
                .reset_index()
                .sort_values("mean_auc", ascending=False)
            )
            save_dataframe(perf_sam, output_path / f"performance_by_sampler_{model_name}.xlsx", index=False)
        except Exception as exc:
            raise RuntimeError("Sampler summary export failed.") from exc

    summary_df = pd.DataFrame(summary_rows)
    summary_df = sort_summary_by_primary_metric(summary_df, search_cfg.scoring)
    if not summary_df.empty and "pooled_auc" in summary_df.columns and "pooled_roc_auc" not in summary_df.columns:
        summary_df["pooled_roc_auc"] = summary_df["pooled_auc"]
    save_dataframe(summary_df, output_path / "summary_by_model.xlsx", index=False)

    fold_all = pd.concat(fold_frames, ignore_index=True) if fold_frames else pd.DataFrame()
    if config.output.save_fold_metrics and not fold_all.empty:
        save_dataframe(fold_all, output_path / "fold_metrics_all_models.xlsx", index=False)

    if config.output.save_feature_frequencies and feature_frames:
        save_dataframe(pd.concat(feature_frames, ignore_index=True), output_path / "feature_selection_frequency.xlsx", index=False)
    if selector_frames:
        save_dataframe(pd.concat(selector_frames, ignore_index=True), output_path / "selector_choice_counts.xlsx", index=False)
    if sampler_frames:
        save_dataframe(pd.concat(sampler_frames, ignore_index=True), output_path / "sampler_choice_counts.xlsx", index=False)

    if summary_df.empty:
        raise RuntimeError("No model results were generated.")
    best_model = str(summary_df.iloc[0]["model"])
    best_metrics = summary_df.iloc[0].to_dict()
    save_json({"best_model": best_model, "best_metrics": best_metrics, "metric_level": metric_level, "scope": "internal performance, conditional on selection"}, output_path / "best_model_report.json")

    effect_df = compute_effect_size_vs_chance(fold_all)
    if not effect_df.empty:
        save_dataframe(effect_df, output_path / "effect_size_vs_chance.xlsx", index=False)
    comparison_df = compute_model_comparison_stats(fold_all, primary_metric=search_cfg.scoring, best_model=best_model)
    if not comparison_df.empty:
        save_dataframe(comparison_df, output_path / "model_comparison_stats.xlsx", index=False)

    if config.run_permutation:
        perm_dir = ensure_dir(output_path / "permutation_best_model")
        pipe_template_best, param_list_best = model_param_spaces[best_model]
        perm_summary, perm_dist = permutation_test(
            X=X,
            y=y,
            groups=groups,
            feature_names=feature_names,
            cfg=cv_eff,
            search_cfg=search_cfg,
            pipe_template=pipe_template_best,
            param_list=param_list_best,
            metric_level=metric_level,
            threshold_mode=search_cfg.threshold_mode,
            primary_metric=search_cfg.scoring,
            outer_splits=outer_splits,
            n_permutations=int(config.n_permutations),
            seed=int(seed),
            stats=list(config.perm_stats),
            verbose=max(0, int(config.verbose) - 1),
            group_score_agg=search_cfg.group_score_agg,
            n_boot=int(config.n_boot),
        )
        multiplicity = len(combo_summary) if config.auto_test_combinations else len(summary_df)
        _adjust_candidate_tests(perm_summary, multiplicity)
        perm_summary.insert(0, "model", best_model)
        perm_dist.insert(0, "model", best_model)
        save_dataframe(perm_summary, perm_dir / "permutation_summary.xlsx", index=False)
        save_dataframe(perm_dist, perm_dir / "permutation_distribution.xlsx", index=False)
        perm_fold_all = perm_summary.attrs.get("permutation_fold_metrics_all")
        if isinstance(perm_fold_all, pd.DataFrame) and len(perm_fold_all) > 0:
            save_dataframe(perm_fold_all, perm_dir / "permutation_fold_metrics_all.xlsx", index=False)
        for stat in list(config.perm_stats):
            stat_col = _normalize_permutation_stat_name(stat)
            if stat_col not in perm_dist.columns:
                continue
            fig, ax = plt.subplots(figsize=(5.0, 3.5))
            vals = perm_dist[stat_col].astype(float).values
            vals = vals[np.isfinite(vals)]
            ax.hist(vals, bins=30, alpha=0.8)
            obs = float(perm_summary.iloc[0][stat_col]) if (len(perm_summary) > 0 and stat_col in perm_summary.columns) else float("nan")
            if np.isfinite(obs):
                ax.axvline(obs, linestyle="--", linewidth=2)
            ax.set_title(f"Permutation distribution: {stat_col}")
            ax.set_xlabel(stat_col)
            ax.set_ylabel("count")
            fig.tight_layout()
            save_figure(
                fig,
                str(perm_dir / f"perm_dist_{stat_col}"),
                FigConfig(
                    formats=("png",),
                    dpi=300,
                    font_family=str(config.output.fig_font_family),
                    font_size=int(config.output.fig_font_size),
                    transparent=False,
                ),
            )
            plt.close(fig)

    if config.run_shap or config.run_xai_fallback:
        xai_dir = ensure_dir(output_path / "xai_best_model")
        pipe_template_best, param_list_best = model_param_spaces[best_model]
        best_fit = fit_best_pipeline_on_full_data(
            X=X,
            y=y,
            groups=groups,
            pipe_template=pipe_template_best,
            param_list=param_list_best,
            cfg=cv_eff,
            search_cfg=search_cfg,
            primary_metric=search_cfg.scoring,
            threshold_mode=search_cfg.threshold_mode,
            metric_level=metric_level,
            group_score_agg=search_cfg.group_score_agg,
        )
        with open(xai_dir / "best_pipeline_repr.txt", "w", encoding="utf-8") as handle:
            handle.write(str(best_fit))

        if config.run_shap:
            run_shap_analysis(best_fit, X, feature_names, out_dir=str(xai_dir / "shap"), seed=int(seed))
        if config.run_xai_fallback or (config.run_shap and not HAS_SHAP):
            run_xai_fallback(
                best_fit,
                X,
                y,
                feature_names,
                out_dir=str(xai_dir / "fallback"),
                seed=int(seed),
                scoring=get_scorer_name(search_cfg.scoring),
            )

    if config.run_ablation and config.ablation_sets:
        abl_dir = ensure_dir(output_path / "ablation")
        ablation_specs = parse_ablation_sets(",".join(config.ablation_sets))
        best_pipe_template, _ = model_param_spaces[best_model]
        estimator_best, model_space_best_0 = models_registry[best_model]
        model_space_best = [dict(d) for d in model_space_best_0] if isinstance(model_space_best_0, list) else dict(model_space_best_0)
        ablation_rows = []
        ablation_fold_frames = []

        for idx_set, (set_name, regex) in enumerate(ablation_specs):
            subset_features = [f for f in feature_names if re.search(regex, f)]
            for protected_name in config.data.protected_features:
                if protected_name in feature_names and protected_name not in subset_features:
                    subset_features.append(protected_name)
            subset_features = [f for f in feature_names if f in subset_features]
            if not subset_features:
                continue

            X_subset = prepared["dataframe"][subset_features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
            protected_subset = [subset_features.index(f) for f in config.data.protected_features if f in subset_features]
            if str(config.selector) == "auto":
                selector_spaces_subset = build_selector_spaces(seed, len(subset_features), protected_subset)
            else:
                selector_spaces_subset = selector_spaces_from_key(str(config.selector), seed, len(subset_features), protected_subset)
            if str(config.sampler) == "auto":
                sampler_spaces_subset = build_sampler_spaces(seed, safe_minority_train_rows_for_samplers)
            else:
                sampler_spaces_subset = sampler_spaces_from_key(str(config.sampler), seed, safe_minority_train_rows_for_samplers)

            param_list_subset = build_per_model_param_list(selector_spaces_subset, sampler_spaces_subset, model_space_best)
            pipe_template_subset = make_pipeline_template(estimator_best)
            res_subset = nested_cv_evaluate(
                X=X_subset,
                y=y,
                groups=groups,
                feature_names=subset_features,
                cfg=cv_eff,
                search_cfg=search_cfg,
                pipe_template=pipe_template_subset,
                param_list=param_list_subset,
                primary_metric=search_cfg.scoring,
                threshold_mode=search_cfg.threshold_mode,
                metric_level=metric_level,
                outer_splits=outer_splits,
                model_tag=f"{best_model}_{set_name}",
                verbose=0,
                n_jobs_inner=search_cfg.n_jobs,
                group_score_agg=search_cfg.group_score_agg,
            )
            fold_subset = res_subset["fold_metrics_df"].copy()
            fold_subset.insert(0, "set", set_name)
            fold_subset.insert(1, "n_features_subset", int(len(subset_features)))
            ablation_fold_frames.append(fold_subset)
            ablation_rows.append(
                build_evaluation_summary_row(
                    identifier_fields={"set": set_name, "n_features": int(len(subset_features)), "model": best_model},
                    fold_df=fold_subset,
                    res=res_subset,
                    primary_metric=search_cfg.scoring,
                    threshold_mode=search_cfg.threshold_mode,
                    metric_level=metric_level,
                    group_score_agg=search_cfg.group_score_agg,
                    n_boot=int(config.n_boot),
                    seed=int(seed) + int(idx_set),
                )
            )

        if ablation_rows:
            save_dataframe(pd.DataFrame(ablation_rows), abl_dir / "ablation_summary.xlsx", index=False)
        if ablation_fold_frames:
            save_dataframe(pd.concat(ablation_fold_frames, ignore_index=True), abl_dir / "ablation_fold_metrics_all.xlsx", index=False)

    return {
        "summary": summary_df,
        "fold_metrics": fold_all,
        "results_by_model": results_by_model,
        "best_model": best_model,
        "dataset_profile": profile,
        "output_dir": str(output_path),
    }


def run_pipeline(config: PipelineConfig) -> Dict[str, Any]:
    seeds = tuple(int(s) for s in (config.seeds if config.seeds else (config.cv.seed,)))
    if len(seeds) != len(set(seeds)):
        raise ValueError("Duplicate random seeds.")
    root_out = ensure_dir(config.output.output_dir)
    if any(root_out.iterdir()):
        raise FileExistsError("Choose an empty output directory for this analysis.")

    if len(seeds) == 1:
        return run_single_seed(config, output_dir=str(root_out), seed=int(seeds[0]))

    rank_key, fallback_key = get_model_rank_keys(config.search.scoring)
    per_seed_results: Dict[int, Dict[str, Any]] = {}
    per_seed_summaries: Dict[str, Dict[str, Any]] = {}
    for seed in seeds:
        seed_out = ensure_dir(root_out / f"seed_{int(seed)}")
        seed_result = run_single_seed(config, output_dir=str(seed_out), seed=int(seed))
        per_seed_results[int(seed)] = seed_result

        summary_df = seed_result.get("summary")
        best_model = seed_result.get("best_model", "")
        best_metric = float("nan")
        metric_name = rank_key
        if isinstance(summary_df, pd.DataFrame) and len(summary_df) > 0:
            best_row = summary_df.iloc[0]
            if rank_key in best_row.index:
                best_metric = float(best_row[rank_key])
                metric_name = rank_key
            elif fallback_key in best_row.index:
                best_metric = float(best_row[fallback_key])
                metric_name = fallback_key
        per_seed_summaries[str(seed)] = {
            "best_model": str(best_model),
            "best_metric_name": str(metric_name),
            "best_metric_value": best_metric,
            "output_dir": seed_result.get("output_dir", ""),
        }

    aggregate_across_seeds(str(root_out))
    return {
        "multi_seed": True,
        "seeds": list(seeds),
        "output_dir": str(root_out),
        "per_seed_results": {str(k): v.get("output_dir", "") for k, v in per_seed_results.items()},
        "per_seed_summaries": per_seed_summaries,
    }


def _parse_csv_argument(text: Optional[str]) -> Optional[Tuple[str, ...]]:
    if text is None:
        return None
    values = tuple(item.strip() for item in str(text).split(",") if item.strip())
    return values if values else None


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    if args.study_benchmark:
        args = argparse.Namespace(**vars(args))
        args.models = args.combo_models = ",".join(STUDY_MODELS)
        args.enable_xgboost = args.auto_test_combinations = True
        args.combo_selectors = ",".join(SELECTOR_KEYS)
        args.combo_samplers = ",".join(STUDY_SAMPLERS)
    data_config = DataConfig(
        input_path=str(args.input),
        sheet_name=(str(args.sheet) if args.sheet is not None else None),
        id_col=args.id_col,
        label_col=args.label_col,
        group_col=args.group_col,
        include_regex=args.include_regex,
        exclude_regex=args.exclude_regex,
        positive_labels=_parse_csv_argument(args.positive_labels),
        negative_labels=_parse_csv_argument(args.negative_labels),
        repeated_measure_strategy=str(args.repeated_measure_strategy),
        protected_features=_parse_csv_argument(args.protected_features) or tuple(),
    )
    cv_config = CVConfig(
        outer_splits=int(args.outer_splits),
        outer_repeats=int(args.outer_repeats),
        inner_splits=int(args.inner_splits),
        seed=int(args.random_state),
    )
    search_config = SearchConfig(
        method=str(args.search),
        n_iter=int(args.n_iter),
        scoring=str(args.scoring),
        threshold_mode=str(args.threshold_mode),
        n_jobs=int(args.n_jobs),
        random_state=int(args.random_state),
        error_score=float("nan"),
        metric_level=str(args.metric_level),
        group_score_agg=str(args.group_score_agg),
    )
    output_config = OutputConfig(
        output_dir=str(args.output_dir),
        save_fold_metrics=True,
        save_oof_predictions=True,
        save_feature_frequencies=True,
        fig_formats=_normalize_fig_formats(args.fig_formats),
        fig_dpi=int(args.fig_dpi),
        fig_font_family=str(args.fig_font_family),
        fig_font_size=int(args.fig_font_size),
    )

    model_names = _parse_csv_argument(args.models) or DEFAULT_MODELS
    seeds = tuple(_parse_int_list_csv(args.seeds)) if str(args.seeds).strip() else (int(args.random_state),)

    return PipelineConfig(
        data=data_config,
        cv=cv_config,
        search=search_config,
        output=output_config,
        models=tuple(model_names),
        seeds=seeds,
        n_boot=int(args.n_boot),
        run_permutation=bool(args.run_permutation),
        n_permutations=int(args.n_permutations),
        perm_stats=_parse_csv_argument(args.perm_stats) or ("pooled_auc", "balanced_accuracy", "accuracy"),
        enable_xgboost=bool(args.enable_xgboost),
        run_shap=bool(args.run_shap),
        run_xai_fallback=bool(args.run_xai_fallback),
        selector=str(args.selector),
        sampler=str(args.sampler),
        auto_test_combinations=bool(args.auto_test_combinations),
        combo_models=_parse_csv_argument(args.combo_models) or tuple(),
        combo_selectors=_parse_csv_argument(args.combo_selectors) or tuple(),
        combo_samplers=_parse_csv_argument(args.combo_samplers) or tuple(),
        run_ablation=bool(args.run_ablation),
        ablation_sets=_parse_csv_argument(args.ablation_sets) or tuple(),
        verbose=int(args.verbose),
    )


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generic EEG machine-learning pipeline")
    parser.add_argument("--input", required=True, help="Excel or CSV file containing the feature table.")
    parser.add_argument("--sheet", default=None, help="Sheet name for Excel input. Default: first sheet.")
    parser.add_argument("--id-col", default=None, help="ID column name or zero-based index.")
    parser.add_argument("--label-col", default=None, help="Label column name or zero-based index.")
    parser.add_argument("--group-col", default=None, help="Group column for repeated measures. Default: id-col.")
    parser.add_argument("--include-regex", default=None, help="Regex used to keep feature columns.")
    parser.add_argument("--exclude-regex", default=None, help="Regex used to drop feature columns.")
    parser.add_argument(
        "--positive-labels",
        default="",
        help="Comma-separated labels mapped to the positive class. Empty uses automatic binary mapping.",
    )
    parser.add_argument(
        "--negative-labels",
        default="",
        help="Comma-separated labels mapped to the negative class. Empty uses automatic binary mapping.",
    )
    parser.add_argument(
        "--repeated-measure-strategy",
        default="none",
        choices=["none", "aggregate_mean", "aggregate_median", "random_one"],
        help="How to handle repeated observations that share the same group.",
    )
    parser.add_argument(
        "--protected-features",
        default="",
        help="Comma-separated feature names that must survive feature selection.",
    )

    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--outer-repeats", type=int, default=1)
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--metric-level", default="auto", choices=["auto", "row", "group"])
    parser.add_argument("--group-score-agg", default="mean", choices=["mean", "median"])
    parser.add_argument("--search", default="random", choices=["grid", "random"])
    parser.add_argument("--n-iter", type=int, default=30, help="Randomized-search iterations per model family.")
    parser.add_argument("--scoring", default="roc_auc", choices=["roc_auc", "balanced_accuracy"])
    parser.add_argument("--threshold-mode", default="youden", choices=["default", "youden"])
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--seeds",
        default="",
        help="Comma-separated seeds for repeated full-pipeline execution. Empty uses --random-state.",
    )

    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help=(
            "Comma-separated model names. Accepted aliases include: "
            "logreg, svm_rbf, random_forest, gradient_boosting, svm_linearsvc, "
            "ridge_classifier, lda, lda_shrinkage, qda, mlp, balanced_random_forest, xgboost."
        ),
    )
    parser.add_argument(
        "--study-benchmark", action="store_true",
        help="Use the 396 fixed combinations in Supplement S1.7, overriding model and combination lists. "
             "Specify validation and search budgets separately.",
    )
    parser.add_argument("--enable-xgboost", action="store_true", help="Enable XGBoost when xgboost is installed.")
    parser.add_argument("--selector", default="auto", help=f"auto or one of: {','.join(SELECTOR_KEYS)}")
    parser.add_argument("--sampler", default="auto", help=f"auto or one of: {','.join(SAMPLER_KEYS)}")
    parser.add_argument("--auto-test-combinations", action="store_true", dest="auto_test_combinations")
    parser.add_argument("--combo-models", default="", help="Comma-separated subset of models for combination testing.")
    parser.add_argument("--combo-selectors", default="", help="Comma-separated selector keys for combination testing.")
    parser.add_argument("--combo-samplers", default="", help="Comma-separated sampler keys for combination testing.")

    parser.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples for 95%% CI.")
    parser.add_argument("--run-permutation", action="store_true", dest="run_permutation")
    parser.add_argument("--n-permutations", type=int, default=200)
    parser.add_argument(
        "--perm-stats",
        default="pooled_auc,balanced_accuracy,accuracy",
        help="Comma-separated statistics for permutation p-values.",
    )

    parser.add_argument("--run-shap", action="store_true")
    parser.add_argument("--run-xai-fallback", action="store_true")
    parser.add_argument("--run-ablation", action="store_true")
    parser.add_argument(
        "--ablation-sets",
        default="",
        help="Optional generic feature subsets as NAME:REGEX,NAME2:REGEX2 for ablation on the best model family.",
    )

    parser.add_argument("--fig-formats", default="tiff")
    parser.add_argument("--fig-dpi", type=int, default=600)
    parser.add_argument("--fig-font-family", default="Times New Roman")
    parser.add_argument("--fig-font-size", type=int, default=10)

    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--verbose", type=int, default=1)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_argparser()
    args = parser.parse_args(argv)
    config = config_from_args(args)

    results = run_pipeline(config)

    if results.get("multi_seed"):
        print(f"Completed multi-seed run for seeds={results['seeds']}")
        print(f"Root output directory: {results['output_dir']}")
        for seed in results.get("seeds", []):
            seed_info = results.get("per_seed_summaries", {}).get(str(seed), {})
            best_model = seed_info.get("best_model", "NA")
            metric_name = seed_info.get("best_metric_name", "metric")
            metric_value = seed_info.get("best_metric_value", float("nan"))
            if np.isfinite(metric_value):
                print(f"seed={seed}: best_model={best_model}, {metric_name}={metric_value:.6f}")
            else:
                print(f"seed={seed}: best_model={best_model}, {metric_name}=nan")
    else:
        summary_df = results["summary"]
        with pd.option_context("display.max_columns", None, "display.width", 200):
            print(summary_df.to_string(index=False))
        print(f"\nBest model: {results['best_model']}")
        print(f"Results saved to: {results['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
