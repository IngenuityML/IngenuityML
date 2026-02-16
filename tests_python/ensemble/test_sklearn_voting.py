#!/usr/bin/env python3
"""Voting ensembles versus sklearn."""

import os
import sys
import unittest

import numpy as np
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import VotingClassifier as SkVotingClassifier
from sklearn.ensemble import VotingRegressor as SkVotingRegressor
from sklearn.linear_model import LinearRegression as SkLinearRegression
from sklearn.linear_model import Ridge as SkRidge
from sklearn.naive_bayes import GaussianNB as SkGaussianNB

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.ensemble as ing_ens
import ingenuityml.linear_model as ing_lin
import ingenuityml.naive_bayes as ing_nb


class TestVoting(unittest.TestCase):
    def test_voting_regressor_matches_sklearn(self):
        X, y = make_regression(n_samples=40, n_features=5, noise=0.1, random_state=0)
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        actual = ing_ens.VotingRegressor(
            [("linear", ing_lin.LinearRegression()), ("ridge", ing_lin.Ridge())]
        )
        expected = SkVotingRegressor([("linear", SkLinearRegression()), ("ridge", SkRidge())])
        actual.fit(X, y)
        expected.fit(X, y)
        np.testing.assert_allclose(actual.predict(X), expected.predict(X), rtol=1e-10, atol=1e-10)

    def test_voting_classifier_matches_sklearn(self):
        X, y = make_classification(
            n_samples=80, n_features=4, n_informative=3, n_redundant=0, random_state=0
        )
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        actual = ing_ens.VotingClassifier(
            [("nb", ing_nb.GaussianNB()), ("nb2", ing_nb.GaussianNB())], voting="soft"
        )
        expected = SkVotingClassifier(
            [("nb", SkGaussianNB()), ("nb2", SkGaussianNB())], voting="soft"
        )
        actual.fit(X, y)
        expected.fit(X, y)
        np.testing.assert_array_equal(actual.predict(X), expected.predict(X))
        np.testing.assert_allclose(actual.predict_proba(X), expected.predict_proba(X), rtol=1e-10, atol=1e-10)

        hard = ing_ens.VotingClassifier(
            [("nb", ing_nb.GaussianNB()), ("nb2", ing_nb.GaussianNB())], voting="hard"
        )
        hard_expected = SkVotingClassifier(
            [("nb", SkGaussianNB()), ("nb2", SkGaussianNB())], voting="hard"
        )
        hard.fit(X, y)
        hard_expected.fit(X, y)
        np.testing.assert_array_equal(hard.predict(X), hard_expected.predict(X))


if __name__ == "__main__":
    unittest.main()
