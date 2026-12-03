import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.experiments.naive_bayes.config import GREEDY_BIN_GRID, GREEDY_PENALTY_GRID
from src.experiments.naive_bayes.export_categorical import export_candidate
from src.experiments.naive_bayes.export_kdb import export_weighted_kdb
from src.experiments.naive_bayes.run_naive_bayes import _ranking_loss
from src.experiments.naive_bayes.run_tuning import _select_grid_settings
from src.experiments.naive_bayes.utils.pipeline import fit_categorical
from src.experiments.naive_bayes.utils.preprocessing import NaiveBayesBinner, _clean_kdb_pair


class NaiveBayesExperimentsTest(unittest.TestCase):
    def test_weighted_kdb_export_matches_sample_ids_and_is_reproducible(self):
        train = pd.DataFrame({
            "id": [f"train{i}" for i in range(12)],
            "jumlah_hyperlink": range(12),
            "domain_dengan_copyright": [0] * 6 + [1] * 6,
            "target": [0] * 6 + [1] * 6,
        })
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "test.csv").write_text("id,jumlah_hyperlink,domain_dengan_copyright\n0007,2,0\n0042,9,1\n")
            sample = root / "sample_submission.csv"
            sample.write_text("id,target\n0007,0.5\n0042,0.5\n")
            out = root / "submission.csv"
            result = export_weighted_kdb(train, data_dir=root, output_path=out)
            self.assertEqual(list(result.columns), ["id", "target"])
            self.assertEqual(result["id"].tolist(), ["0007", "0042"])
            self.assertTrue(result["target"].between(0, 1).all())
            self.assertLess(result["target"].iloc[0], result["target"].iloc[1])
            csv = out.read_bytes()
            export_weighted_kdb(train, data_dir=root, output_path=out)
            self.assertEqual(out.read_bytes(), csv)

            sample.write_text("id,target\n0042,0.5\n0007,0.5\n")
            with self.assertRaisesRegex(ValueError, "sample submission in order"):
                export_weighted_kdb(train, data_dir=root, output_path=out)
            self.assertEqual(out.read_bytes(), csv)

    def test_joint_search_can_reach_a_combination_greedy_misses(self):
        scores = {(b, p): 0.8 for b in GREEDY_BIN_GRID for p in GREEDY_PENALTY_GRID}
        self.assertEqual(_select_grid_settings(scores), dict.fromkeys(("frozen", "greedy", "grid"), (16, 0.003)))
        scores[16, 0.003] = 0.85
        scores[16, 0.001] = 0.9
        scores[24, 0.001] = 0.91
        settings = _select_grid_settings(scores)
        self.assertEqual(settings["greedy"], (16, 0.001))
        self.assertEqual(settings["grid"], (24, 0.001))

    def test_kdb_cleaning_keeps_medians_fold_local_and_handles_sentinels_by_variant(self):
        train = pd.DataFrame({
            "jumlah_hyperlink": [2, np.nan, 6],
            "usia_domain": [-1, 10, 13],
            "formulir_login": [0, np.nan, 1],
        })
        evaluation = pd.DataFrame({
            "jumlah_hyperlink": [np.nan, 100],
            "usia_domain": [-1, 7],
            "formulir_login": [np.nan, 0],
        })
        clean_train, clean_eval = _clean_kdb_pair(train, evaluation, "median_with_indicators")
        self.assertEqual(clean_eval["jumlah_hyperlink"].tolist(), [4, 100])
        self.assertEqual(clean_train["jumlah_hyperlink__missing"].tolist(), [0, 1, 0])
        self.assertEqual(clean_eval["jumlah_hyperlink__missing"].tolist(), [1, 0])
        self.assertEqual(clean_eval["usia_domain"].tolist(), [-1, 7])
        self.assertTrue(pd.isna(clean_eval.loc[0, "formulir_login"]))
        self.assertTrue(pd.isna(evaluation.loc[0, "jumlah_hyperlink"]))

        _, clean_eval = _clean_kdb_pair(train, evaluation, "pic4_no_imputation")
        self.assertListEqual(clean_eval.columns.tolist(), evaluation.columns.tolist())
        self.assertTrue(clean_eval.iloc[0].isna().all())
        self.assertEqual(clean_eval.loc[1, "usia_domain"], 7)

    def test_pic4_imputation_uses_training_mean_and_mode_after_sentinel_conversion(self):
        train = pd.DataFrame({
            "jumlah_hyperlink": [2, np.nan, 7, 12],
            "usia_domain": [-1, 10, 13, 16],
            "formulir_login": [1, np.nan, 1, 0],
        })
        evaluation = pd.DataFrame({
            "jumlah_hyperlink": [np.nan, 100],
            "usia_domain": [-1, 7],
            "formulir_login": [np.nan, 0],
        })
        clean_train, clean_eval = _clean_kdb_pair(train, evaluation, "pic4_with_imputation")
        self.assertEqual(clean_eval.iloc[0].tolist(), [7, 13, 1])
        self.assertEqual(clean_train.loc[0, "usia_domain"], 13)
        self.assertEqual(clean_eval.iloc[1].tolist(), [100, 7, 0])
        self.assertListEqual(clean_eval.columns.tolist(), evaluation.columns.tolist())

    def test_pic4_standardization_fits_scaling_on_training_nonbinary_features(self):
        train = pd.DataFrame({"jumlah_hyperlink": [0, 4, np.nan], "formulir_login": [1, 0, 1]})
        evaluation = pd.DataFrame({"jumlah_hyperlink": [100, np.nan], "formulir_login": [0, np.nan]})
        clean_train, clean_eval = _clean_kdb_pair(train, evaluation, "pic4_with_standardization")
        self.assertAlmostEqual(clean_train["jumlah_hyperlink"].mean(), 0)
        self.assertAlmostEqual(clean_eval.loc[0, "jumlah_hyperlink"], 98 / np.std([0, 4, 2]))
        self.assertEqual(clean_eval.loc[1, "jumlah_hyperlink"], 0)
        self.assertEqual(clean_eval["formulir_login"].tolist(), [0, 1])

    def test_pair_alpha_equal_to_default_is_exact_and_override_is_isolated(self):
        X = pd.DataFrame({
            "domain_dengan_copyright": [0, 1, 1, 1, 0],
            "jumlah_hyperlink": [0, 0, np.nan, 3, 1],
            "other": [0, 1, 0, 1, 0],
        })
        y = [0, 0, 1, 1, 1]
        prep = NaiveBayesBinner(64, hyperlink_pair="domain_dengan_copyright")
        encoded = prep.fit_transform(X)
        original = fit_categorical(prep, encoded, y, 0.01)
        same = fit_categorical(prep, encoded, y, 0.01, alpha_pair=0.01)
        tuned = fit_categorical(prep, encoded, y, 0.01, alpha_pair=0.3)
        np.testing.assert_array_equal(original.predict_proba(encoded), same.predict_proba(encoded))
        self.assertFalse(np.array_equal(original.log_likelihoods_[0], tuned.log_likelihoods_[0]))
        np.testing.assert_array_equal(original.log_likelihoods_[1], tuned.log_likelihoods_[1])
        with self.assertRaisesRegex(ValueError, "finite positive"):
            fit_categorical(prep, encoded, y, 0.01, alpha_pair=0)

    def test_hyperlink_pair_replaces_both_features_without_losing_missing_category(self):
        X = pd.DataFrame({
            "domain_dengan_copyright": [0, 1, 1, 1],
            "jumlah_hyperlink": [0, 0, np.nan, 3],
            "other": [0, 1, 0, 1],
        })
        ordinary = NaiveBayesBinner(64)
        old = ordinary.fit_transform(X)
        prep = NaiveBayesBinner(64, hyperlink_pair="domain_dengan_copyright")
        encoded = prep.fit_transform(X)
        self.assertEqual(prep.cardinalities_, [
            ordinary.cardinalities_[1] * ordinary.cardinalities_[0], ordinary.cardinalities_[2],
        ])
        np.testing.assert_array_equal(encoded[:, 0], old[:, 1] * ordinary.cardinalities_[0] + old[:, 0])
        np.testing.assert_array_equal(encoded[:, 1], old[:, 2])
        self.assertEqual(len(np.unique(encoded[:, 0])), 4)

    def test_ranking_loss_counts_ties_and_compares_against_all_opposing_rows(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.6, 0.2, 0.6])
        loss = _ranking_loss(labels, scores)
        np.testing.assert_allclose(loss, [0, 0.75, 0.5, 0.25])
        self.assertAlmostEqual(loss[labels == 1].mean(), 1 - roc_auc_score(labels, scores))

    def test_categorical_binner_keeps_missing_zero_and_unseen_values_separate(self):
        X = pd.DataFrame({"count": [0, 1, 3, np.nan], "continuous": [0, 0.1, 0.2, 0.9]})
        binner = NaiveBayesBinner(4)
        train_codes = binner.fit_transform(X)
        test = pd.DataFrame({"count": [np.nan, 0, 99], "continuous": [np.nan, 0, 999]})
        test_codes = binner.transform(test)
        self.assertEqual(test_codes[:, 0].tolist(), [0, train_codes[0, 0], 1])
        self.assertEqual(test_codes[:2, 1].tolist(), [0, 1])
        self.assertTrue((test_codes < binner.cardinalities_).all())

    def test_export_preserves_leading_zero_ids_and_validates_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "train.csv").write_text("id,value,target\n1,1,0\n2,2,0\n3,5,1\n4,6,1\n")
            (root / "test.csv").write_text("id,value\n0007,1\n0042,6\n")
            sample = root / "sample_submission.csv"
            sample.write_text("id,target\n0007,0.5\n0042,0.5\n")
            train = pd.read_csv(root / "train.csv")
            selected = {"family": "categorical", "n_bins": 4, "alpha": 0.01}
            export_candidate(train, selected, data_dir=root, output_dir=root / "out")
            result = pd.read_csv(root / "out" / "submission.csv", dtype={"id": str})
            self.assertEqual(list(result.columns), ["id", "target"])
            self.assertEqual(result["id"].tolist(), ["0007", "0042"])
            self.assertTrue(np.isfinite(result["target"]).all())
            self.assertTrue(result["target"].between(0, 1).all())
            self.assertTrue((root / "out" / "candidate_pipeline.joblib").is_file())

            sample.write_text("id,target\n0042,0.5\n0007,0.5\n")
            with self.assertRaisesRegex(ValueError, "sample submission in order"):
                export_candidate(train, selected, data_dir=root, output_dir=root / "out")
