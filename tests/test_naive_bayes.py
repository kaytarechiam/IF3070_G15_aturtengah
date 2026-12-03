import unittest

import numpy as np
from sklearn.naive_bayes import CategoricalNB

from src.models.naive_bayes import CategoricalNaiveBayes


class CategoricalNaiveBayesTest(unittest.TestCase):
    def test_matches_sklearn_on_categories_absent_from_training(self):
        X = [[0, 0], [0, 1], [1, 1], [1, 2], [1, 0]]
        y = [0, 0, 1, 1, 1]
        cardinalities = [3, 4]
        probe = [[0, 1], [1, 2], [2, 3]]
        scratch = CategoricalNaiveBayes(alpha=0.1).fit(X, y, cardinalities)
        ref = CategoricalNB(alpha=0.1, min_categories=cardinalities).fit(X, y)
        np.testing.assert_allclose(scratch.predict_proba(probe), ref.predict_proba(probe))
        np.testing.assert_array_equal(scratch.predict(probe), ref.predict(probe))
