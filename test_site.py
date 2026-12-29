from pathlib import Path
import unittest

import numpy as np

import algebra_site
from build_site import build
from experiments.operations import answers, rename
from experiments.panels import read_panel
from experiments.table_fit import TableConfig, train_mask
from experiments.unseen import Constraints

DOCS = Path(__file__).resolve().parent / "docs"


class PublicData(unittest.TestCase):
    def test_public_data_matches_reports(self):
        for name, render in [("data", build), ("algebra-data", algebra_site.render)]:
            self.assertTrue(
                (DOCS / f"{name}.js").read_text() == render(),
                "Refresh with python build_site.py",
            )

    def test_scores_are_all_and_only_unseen_rows(self):
        field = np.array(algebra_site.data()["field"])
        seed = 7200
        cfg = TableConfig("bits", "left", "relu", 256, seed, 0.25, 600)
        mask = train_mask(cfg, 16)
        y = rename(answers("bits", seed), seed)
        np.testing.assert_array_equal(field[:, 0], np.flatnonzero(~mask))
        np.testing.assert_array_equal(field[:, 1], y[~mask])
        raw = field[:, 2:]
        self.assertEqual(raw.shape, (3072, 16))
        np.testing.assert_allclose(raw.mean(axis=1), 0, atol=1e-7)
        residual = Constraints(mask).residual(raw)[~mask]
        rows = read_panel("score_field.csv")
        for name, scores, correct in (("raw", raw, 87), ("residual", residual, 2579)):
            guess = scores.argmax(axis=1)
            np.testing.assert_array_equal(guess, [int(r[name + "_pick"]) for r in rows])
            self.assertEqual(np.sum(guess == y[~mask]), correct)
