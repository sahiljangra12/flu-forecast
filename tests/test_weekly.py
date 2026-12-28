"""The tests use public weekly data. No private model or training dependencies required."""
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd

from flu import weekly
from scripts.build_site import read_weekly
from scripts.check_submission import check
from scripts.weekly import current_reference


class WeeklyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = weekly.ROOT / "results" / "submissions"
        cls.path = cls.archive / "2026-12-26-all-models.csv"
        cls.d = pd.read_csv(cls.path, dtype={"location": str})
        cls.ref = pd.Timestamp("2026-12-26")

    def test_v2_unchanged(self):
        self.assertEqual(weekly.choose_engine("auto", None), "v2")
        _, out = weekly.select(self.d, self.ref, "v2")
        real = pd.read_csv(self.archive / "2026-12-26-SahilLab-Trio.csv", dtype={"location": str})
        pd.testing.assert_frame_equal(out.reset_index(drop=True), real)
        self.assertEqual(read_weekly(self.path)[1], "v2")
        self.assertEqual(read_weekly(self.archive / "2026-11-28-all-models.csv")[1], "v1")

    def test_selected_output_drives_website_and_file(self):
        for engine in ("full", "lite"):
            tag = weekly.VERSIONS[engine]
            extra = self.d[self.d.model == "ensemble"].copy()
            extra["value"] += 1
            extra["model"] = tag
            with patch.object(weekly, "candidate", return_value=extra):
                frame, out = weekly.select(self.d, self.ref, engine)
            self.assertEqual(len(out), 4876)
            with TemporaryDirectory() as tmp:
                src = Path(tmp) / self.path.name
                target = src.with_name("2026-12-26-SahilLab-Trio.csv")
                frame.to_csv(src, index=False)
                out.to_csv(target, index=False)
                self.assertEqual(check(target, check_window=False), [])
                published, label = read_weekly(src)
                self.assertEqual(label, weekly.LABELS[tag])
                self.assertTrue((published[published.model == "ensemble"].value.to_numpy() ==
                                 published[published.model == "v2_control"].value.to_numpy()+1).all())
                out.iloc[:-1].to_csv(target, index=False)
                self.assertTrue(check(target, check_window=False))
                with self.assertRaises(ValueError):
                    read_weekly(src)

    def test_guardrails(self):
        with self.assertRaises(ValueError):
            weekly.choose_engine("full", None)
        with self.assertRaises(ValueError):
            weekly.select(self.d.iloc[:-1], self.ref, "v2")
        with self.assertRaises(ValueError):
            weekly.select(self.d, self.ref + pd.Timedelta(weeks=1), "v2")
        with self.assertRaises(ValueError):
            weekly.selected_model(["ensemble", "trio_v31", "trio_v31_lite"])
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "model.py").write_text("unexpected file")
            with self.assertRaises(ValueError):
                weekly.install_private(tmp, Path(tmp))

    def test_calendar(self):
        et = ZoneInfo("America/New_York")
        self.assertEqual(str(current_reference(datetime(2026,12,30,16,tzinfo=et))), "2027-01-02")
        for d in [(2026,12,30,23), (2026,12,29,14), (2027,6,2,14)]:
            with self.assertRaises(ValueError):
                current_reference(datetime(*d,tzinfo=et))
