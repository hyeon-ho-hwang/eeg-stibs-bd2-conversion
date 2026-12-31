"""Regression checks for synthetic data, validation and participant separation."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import eeg_nested_cv_core as engine


class Safeguards(unittest.TestCase):
    def test_study_benchmark(self):
        args = engine.build_argparser().parse_args(["--input", "synthetic.csv", "--study-benchmark"])
        cfg = engine.config_from_args(args)
        self.assertTrue(cfg.auto_test_combinations and cfg.enable_xgboost)
        self.assertEqual(cfg.models, cfg.combo_models)
        self.assertNotIn("QDA", cfg.models)
        self.assertNotIn("under", cfg.combo_samplers)
        models = engine.build_candidate_models(42, cfg.enable_xgboost, "random")
        selected = engine._subset_models_for_combo(models, cfg.combo_models)
        self.assertEqual(len(selected), 11)
        with self.assertRaises(ValueError):
            engine._subset_models_for_combo(selected, ["QDA"])
        trial = engine.SearchConfig(n_iter=1, n_jobs=1)
        combinations = set()
        for key, (classifier, space) in selected.items():
            for selector in cfg.combo_selectors:
                for sampler in cfg.combo_samplers:
                    selectors = engine.selector_spaces_from_key(selector, 42, 46, None)
                    samplers = engine.sampler_spaces_from_key(sampler, 42, 12)
                    params = engine.build_per_model_param_list(selectors, samplers, space)
                    draw = engine._candidate_param_iter(params, trial)[0]
                    engine.make_pipeline_template(classifier).set_params(**draw)
                    combinations.add((key, selector, sampler))
        self.assertEqual(len(combinations), 396)

    def test_headers_and_identifiers(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "fixture.csv"
            source.write_text("ID,Group,group,F\na,0,0,1\nb,1,1,2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                engine._read_local_table(source)
        with self.assertRaises(ValueError):
            engine._validate_features(pd.DataFrame({"SubjectID": [1, 2]}), ["SubjectID"])

    def test_manifest_matches_oof_units(self):
        y = np.array([0] * 4 + [1] * 4)
        a, b = np.array([0, 1, 4, 5]), np.array([2, 3, 6, 7])
        unique = np.array([f"unit_{k}" for k in (7, 2, 5, 1, 4, 8, 6, 3)])
        repeated = np.repeat(unique[:4], 2)
        for groups, level in [(None, "row"), (unique, "row"), (unique, "group"),
                              (repeated, "row"), (repeated, "group")]:
            manifest = engine.build_outer_split_manifest(
                y=y, groups=groups, outer_splits=[(b, a), (a, b)],
                metric_level=level, outer_splits_per_repeat=2,
            )
            oof = engine._prepare_eval_units(y, groups, level)["row_to_unit"]
            for row, test in zip(manifest.itertuples(), (a, b)):
                self.assertEqual(row.test_unit_ids.split(";"), list(pd.unique(oof[test])))

    def test_repeated_measures(self):
        groups = np.repeat(np.arange(18), [1, 2, 3] * 6)
        y = groups % 2
        X = np.random.default_rng(3).normal(size=(len(y), 3))
        cfg = engine.CVConfig(outer_splits=3, outer_repeats=2, inner_splits=3)
        folds = engine.make_outer_splits(X, y, groups, cfg)
        self.assertEqual(len(folds), 6)
        for train, test in folds:
            self.assertFalse(set(groups[train]) & set(groups[test]))
            inner = engine.make_inner_cv(y[train], groups[train], 4, 3)
            for a, b in inner.split(X[train], y[train], groups[train]):
                self.assertFalse(set(groups[train[a]]) & set(groups[train[b]]))
        shuffled = engine._permute_labels_with_seed(y, groups, seed=7)
        self.assertTrue(all(len(set(shuffled[groups == i])) == 1 for i in set(groups)))

    def test_calibration(self):
        y = [0, 0, 1, 1]
        self.assertAlmostEqual(engine.choose_threshold_youden(y, [.6, .7, .4, .3]), .3)
        with self.assertRaises(ValueError):
            engine.choose_threshold_youden(y, [.1, .2, .3, np.nan])

    def test_inconsistent_participant(self):
        df = pd.DataFrame({"ID": ["a", "a"], "Group": [0, 1]})
        with self.assertRaises(ValueError):
            engine._check_identifiers(df, "ID", "ID", "Group")

    def test_binary_mapping_and_fold_variance(self):
        with self.assertRaises(ValueError):
            engine.map_binary_labels(pd.Series([0, 1, 2]), positive_labels=["1"])
        folds = pd.DataFrame({"model": ["A"] * 6, "fold_within_repeat": [0, 1, 2] * 2,
                              "fold": range(6), "auc": [.6, .7, .8, .71, .77, .81]})
        result = engine.compute_effect_size_vs_chance(folds).loc[0, "t_statistic"]
        expected = (folds.auc.mean() - .5) / (folds.auc.std() * np.sqrt(1 / 6 + 1 / 2))
        self.assertAlmostEqual(result, expected)


if __name__ == "__main__":
    unittest.main()
