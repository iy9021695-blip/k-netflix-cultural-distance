import copy
import unittest

import numpy as np
import pandas as pd

from explore_netflix import select_sample
from k_netflix_model import fit_mixed_logit


class ExploratoryTests(unittest.TestCase):
    def setUp(self):
        self.policy = {"original_definition": "netflix_commissioned_or_planned_original_only",
                       "strict_reviewed_works": [{"work_id": "a", "source": "https://example.org/production"}]}
        self.panel = pd.DataFrame([{
            "work_id": work, "country_iso2": cc, "current_display_verified": verified,
            "current_local_title": "Title", "first_week_top10": outcome,
            "cultural_distance_reported": 1.5, "local_title_verified": 0,
        } for work, cc, verified, outcome in [("a", "JP", True, 1), ("a", "FR", True, 0),
                                              ("b", "JP", True, 1), ("a", "DE", False, 0),
                                              ("a", "US", True, np.nan)]])

    def test_only_strictly_reviewed_and_observed_sample(self):
        before = self.panel.copy(deep=True)
        sample = select_sample(self.panel, self.policy)
        self.assertEqual(len(sample), 2)
        self.assertEqual(set(sample.work_id), {"a"})
        self.assertTrue(sample.historical_local_title_verified_original.eq(0).all())
        self.assertTrue(sample.analysis_stage.eq("exploratory").all())
        pd.testing.assert_frame_equal(before, self.panel)

    def test_duplicate_keys_rejected(self):
        duplicate = pd.concat([self.panel, self.panel.iloc[[0]]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            select_sample(duplicate, self.policy)

    def test_policy_and_missing_source_rejected(self):
        bad = copy.deepcopy(self.policy)
        bad["original_definition"] = "licensed"
        with self.assertRaisesRegex(ValueError, "commissioning policy"):
            select_sample(self.panel, bad)
        bad = copy.deepcopy(self.policy)
        bad["strict_reviewed_works"][0]["source"] = ""
        with self.assertRaisesRegex(ValueError, "unsourced"):
            select_sample(self.panel, bad)

    def test_invalid_prior_rejected(self):
        for prior in [0, -1, np.nan, np.inf]:
            with self.assertRaisesRegex(ValueError, "prior SD"):
                fit_mixed_logit(pd.DataFrame(), controls=[], fixed_effect_prior_sd=prior)

