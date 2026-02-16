#!/usr/bin/env python3
"""Group splitters versus sklearn on the documented examples."""

import os
import sys
import unittest

import numpy as np
from sklearn.model_selection import LeaveOneGroupOut as SkLeaveOneGroupOut
from sklearn.model_selection import LeavePGroupsOut as SkLeavePGroupsOut
from sklearn.model_selection import StratifiedGroupKFold as SkStratifiedGroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "build"))

import ingenuityml.model_selection as ing_ms


def _pairs(splitter, X, y, groups):
    return [(np.array(train), np.array(test)) for train, test in splitter.split(X, y, groups)]


class TestGroupSplitters(unittest.TestCase):
    def test_stratified_group_kfold_matches_sklearn_example(self):
        X = np.ones((17, 2))
        y = np.array([0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float)
        groups = np.array([1, 1, 2, 2, 3, 3, 3, 4, 5, 5, 5, 5, 6, 6, 7, 8, 8], dtype=float)
        ing = _pairs(ing_ms.StratifiedGroupKFold(n_splits=3), X, y, groups)
        sk = list(SkStratifiedGroupKFold(n_splits=3).split(X, y, groups))
        self.assertEqual(len(ing), len(sk))
        for (train, test), (sk_train, sk_test) in zip(ing, sk):
            np.testing.assert_array_equal(train, sk_train)
            np.testing.assert_array_equal(test, sk_test)

    def test_shuffled_stratified_group_kfold_matches_sklearn(self):
        generator = np.random.RandomState(0)
        X = generator.normal(size=(48, 3))
        y = np.array([0, 1] * 24, dtype=float)
        groups = np.repeat(np.arange(12), 4).astype(float)
        ing = _pairs(ing_ms.StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=4), X, y, groups)
        sk = list(SkStratifiedGroupKFold(n_splits=3, shuffle=True, random_state=4).split(X, y, groups))
        self.assertEqual(len(ing), len(sk))
        for (train, test), (sk_train, sk_test) in zip(ing, sk):
            np.testing.assert_array_equal(train, sk_train)
            np.testing.assert_array_equal(test, sk_test)

    def test_leave_one_group_out_matches_sklearn(self):
        X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=float)
        y = np.array([1, 2, 1, 2], dtype=float)
        groups = np.array([1, 1, 2, 2], dtype=float)
        logo = ing_ms.LeaveOneGroupOut()
        self.assertEqual(logo.get_n_splits(groups), 2)
        ing = _pairs(logo, X, y, groups)
        sk = list(SkLeaveOneGroupOut().split(X, y, groups))
        for (train, test), (sk_train, sk_test) in zip(ing, sk):
            np.testing.assert_array_equal(train, sk_train)
            np.testing.assert_array_equal(test, sk_test)

    def test_leave_p_groups_out_matches_sklearn(self):
        X = np.array([[1, 2], [3, 4], [5, 6]], dtype=float)
        y = np.array([1, 2, 1], dtype=float)
        groups = np.array([1, 2, 3], dtype=float)
        lpgo = ing_ms.LeavePGroupsOut(n_groups=2)
        self.assertEqual(lpgo.get_n_splits(groups), 3)
        ing = _pairs(lpgo, X, y, groups)
        sk = list(SkLeavePGroupsOut(n_groups=2).split(X, y, groups))
        self.assertEqual(len(ing), 3)
        for (train, test), (sk_train, sk_test) in zip(ing, sk):
            np.testing.assert_array_equal(train, sk_train)
            np.testing.assert_array_equal(test, sk_test)


if __name__ == "__main__":
    unittest.main()
