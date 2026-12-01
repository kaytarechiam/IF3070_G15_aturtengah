import pickle
import unittest

import numpy as np
from sklearn.naive_bayes import GaussianNB

from src.models.naive_bayes import GaussianNaiveBayes


class GaussianNaiveBayesTest(unittest.TestCase):
    def test_matches_sklearn_and_preserves_class_order(self):
        X = [[0, 10], [1, 11], [2, 10], [4, 9], [5, 10], [6, 9], [7, 11]]
        y = ["phishing"] * 3 + ["legitimate"] * 4
        probe = [[1, 10], [5, 10], [3, 10]]
        model = GaussianNaiveBayes().fit(X, y)
        reference = GaussianNB().fit(X, y)

        np.testing.assert_array_equal(model.classes_, reference.classes_)
        np.testing.assert_array_equal(model.predict(probe), reference.predict(probe))
        np.testing.assert_allclose(model.predict_proba(probe), reference.predict_proba(probe))

    def test_constant_features_leave_only_class_priors(self):
        model = GaussianNaiveBayes().fit([[3], [3], [3]], [0, 1, 1])
        np.testing.assert_allclose(model.predict_proba([[3]]), [[1 / 3, 2 / 3]])

    def test_rejects_missing_features_and_prediction_before_fit(self):
        model = GaussianNaiveBayes()
        with self.assertRaisesRegex(ValueError, "fit"):
            model.predict([[0]])
        with self.assertRaisesRegex(ValueError, "impute"):
            model.fit([[0], [np.nan]], [0, 1])

    def test_serialization_preserves_predictions(self):
        model = GaussianNaiveBayes().fit([[0], [1], [3], [4]], [0, 0, 1, 1])
        restored = pickle.loads(pickle.dumps(model))
        probe = [[0], [4]]
        np.testing.assert_array_equal(restored.predict(probe), [0, 1])
        np.testing.assert_allclose(restored.predict_proba(probe), model.predict_proba(probe))
