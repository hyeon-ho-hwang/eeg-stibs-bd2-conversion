"""Exercise the production nested cross-validation engine on synthetic data."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import eeg_nested_cv_core as engine


def make_synthetic_stibs_dataset(
    n_stable_mdd: int = 75, n_converted_bd2: int = 22, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    n_total = n_stable_mdd + n_converted_bd2
    y = np.array([0] * n_stable_mdd + [1] * n_converted_bd2, dtype=int)
    X = rng.uniform(0.05, 0.25, size=(n_total, 46))

    for idx in (10, 14, 21, 33):
        X[y == 1, idx] += 0.05

    names = ["GlobalSTNRI"] + [f"braSTNRI_ROI{i+1}" for i in range(9)]
    names += [f"braSTIBS_pair{i+1:02d}" for i in range(36)]
    return X, y, names


def main(seed: int = 42) -> None:
    X, y, names = make_synthetic_stibs_dataset(seed=seed)
    cv = engine.CVConfig(outer_splits=3, outer_repeats=2, inner_splits=3, seed=seed)
    search = engine.SearchConfig(n_iter=2, random_state=seed, n_jobs=1)
    model = "MLP"
    estimator, space = engine.build_candidate_models(seed, False, "random")[model]
    selectors = engine.selector_spaces_from_key("kbest_mi", seed, X.shape[1], None)
    samplers = engine.sampler_spaces_from_key("smote", seed, 6)
    result = engine.nested_cv_evaluate(
        X=X, y=y, groups=None, feature_names=names, cfg=cv, search_cfg=search,
        pipe_template=engine.make_pipeline_template(estimator),
        param_list=engine.build_per_model_param_list(selectors, samplers, space),
        primary_metric="roc_auc", threshold_mode="youden", metric_level="row",
    )
    if not np.array_equal(result["y_unit"], y) or len(result["fold_metrics_df"]) != 6:
        raise RuntimeError("Incomplete or misaligned predictions.")
    metrics = engine.compute_binary_metrics(y, result["oof_pred"], result["oof_score"])
    print(f"Synthetic {model} benchmark with {len(y)} participants and {len(names)} predictors")
    print(f"Pooled ROC AUC = {result['pooled_auc']:.4f}")
    print(f"Pooled balanced accuracy = {metrics['balanced_accuracy']:.4f}")


if __name__ == "__main__":
    main()
