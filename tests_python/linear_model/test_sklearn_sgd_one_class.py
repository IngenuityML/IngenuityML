#!/usr/bin/env python3
"""SGD one-class SVM versus sklearn."""

import os
import sys
import unittest

import numpy as np
from sklearn.linear_model import SGDOneClassSVM as SkSGDOneClassSVM

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.linear_model as ing_linear


def toy_points():
    generator = np.random.RandomState(0)
    cloud = generator.normal(size=(40, 3))
    cloud[:20] += np.array([2.0, 0.0, -1.0])
    return cloud


class TestSGDOneClassSVM(unittest.TestCase):
    def test_constant_unshuffled_step_matches_sklearn(self):
        features = toy_points()
        reference = SkSGDOneClassSVM(
            nu=0.3, learning_rate="constant", eta0=0.05, shuffle=False, tol=None, max_iter=30, random_state=0
        )
        reference.fit(features)
        model = ing_linear.SGDOneClassSVM(
            nu=0.3, learning_rate="constant", eta0=0.05, shuffle=False, tol=None, max_iter=30, random_state=0
        )
        model.fit(features)
        np.testing.assert_allclose(np.asarray(model.coef()).ravel(), reference.coef_.ravel(), atol=1e-8)
        np.testing.assert_allclose(model.offset(), reference.offset_.ravel()[0], atol=1e-8)
        self.assertEqual(model.n_iter(), reference.n_iter_)
        np.testing.assert_array_equal(np.asarray(model.predict(features)), reference.predict(features))

    def test_optimal_shuffled_schedule_matches_sklearn(self):
        features = toy_points()
        reference = SkSGDOneClassSVM(nu=0.5, random_state=1, tol=1e-4, max_iter=200)
        reference.fit(features)
        model = ing_linear.SGDOneClassSVM(nu=0.5, random_state=1, tol=1e-4, max_iter=200)
        model.fit(features)
        np.testing.assert_allclose(np.asarray(model.coef()).ravel(), reference.coef_.ravel(), atol=1e-6)
        np.testing.assert_allclose(model.offset(), reference.offset_.ravel()[0], atol=1e-6)
        self.assertEqual(model.n_iter(), reference.n_iter_)
        np.testing.assert_allclose(np.asarray(model.decision_function(features)), reference.decision_function(features), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
