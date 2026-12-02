import unittest

import numpy as np

from src.experiments.naive_bayes.utils.kdb import KDependenceBayes, fit_log_likelihood_weights
from src.experiments.naive_bayes.utils.naive_bayes import CategoricalNaiveBayes


class KDependenceBayesTest(unittest.TestCase):
    def setUp(self):
        self.X = [[0, 0], [0, 1], [1, 0], [1, 1]]
        self.y = [0, 1, 1, 0]
        self.sizes = [3, 3]

    def test_zero_parents_matches_categorical_nb_exactly(self):
        reference = CategoricalNaiveBayes(0.01).fit(self.X, self.y, self.sizes)
        scratch = KDependenceBayes(k=0).fit(self.X, self.y, self.sizes)
        probe = [[0, 1], [1, 1], [2, 2]]
        np.testing.assert_array_equal(scratch.predict_proba(probe), reference.predict_proba(probe))

    def test_unweighted_feature_log_odds_reconstruct_the_binary_score(self):
        model = KDependenceBayes(k=1, m_estimate=2).fit(self.X, self.y, self.sizes)
        probe = [[0, 1], [1, 1], [2, 2]]
        log_odds = np.diff(model._scores(probe), axis=1).ravel()
        components = model.feature_log_odds(probe)
        self.assertEqual(components.shape, (3, 2))
        np.testing.assert_allclose(components.sum(axis=1) + np.diff(model.log_priors_)[0], log_odds)

    def test_numpy_weight_fitting_can_suppress_an_inverted_feature(self):
        features = np.array([[-1, 3], [-2, 6], [1, -3], [2, -6]], dtype=float)
        y = np.array([0, 0, 1, 1])
        prior = np.zeros(4)
        weights, bias = fit_log_likelihood_weights(features, prior, y)
        self.assertTrue((weights >= 0).all())
        self.assertLess(weights[1], 1)
        self.assertGreater(weights[0], weights[1])
        original_logits = features.sum(axis=1)
        weighted_logits = features @ weights + bias
        self.assertLess(
            np.logaddexp(0, (1 - 2 * y) * weighted_logits).mean(),
            np.logaddexp(0, (1 - 2 * y) * original_logits).mean(),
        )

    def test_dependency_learns_xor_and_backs_off_on_unseen_context(self):
        scratch = KDependenceBayes(k=1, m_estimate=2).fit(self.X, self.y, self.sizes)
        self.assertEqual(scratch.parents_, [(), (0,)])
        self.assertEqual(scratch.predict(self.X).tolist(), self.y)

        marginal = (1 + 0.01) / (2 + 3 * 0.01)
        likelihood = np.array([1 + 2 * marginal, 2 * marginal]) / 3
        np.testing.assert_allclose(scratch.predict_proba([[0, 0]])[0], likelihood / likelihood.sum())
        reference = CategoricalNaiveBayes(0.01).fit(self.X, self.y, self.sizes)
        np.testing.assert_allclose(scratch.predict_proba([[2, 1]]), reference.predict_proba([[2, 1]]))
