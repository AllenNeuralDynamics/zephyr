"""A recording's frame timestamps and breathing sensor are read from parquet or CSV,
by suffix only (:func:`zephyr.signal.read_table`), and preprocess the same either
way; the app's duration column reads either cheaply."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from _synthetic import HAS_FFMPEG, make_dataset

from zephyr.app.measure import TAIL, table_span
from zephyr.config import ClipList, load
from zephyr.preprocess import frame_times, preprocess_clips
from zephyr.signal import read_table

COLUMNS = ["Time", "Signal"]


class ReadTableTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        rng = np.random.default_rng(0)
        self.frame = pd.DataFrame(
            {
                "Time": 100.0 + np.cumsum(rng.uniform(0.001, 0.003, 500)),
                "Signal": rng.normal(500.0, 100.0, 500),
                "Other": rng.integers(0, 9, 500),
            }
        )

    def tearDown(self):
        self._tmp.cleanup()

    def _csv(self, text: str, name: str = "t.csv") -> Path:
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_parquet_and_csv_give_the_same_values(self):
        self.frame.to_parquet(self.root / "t.parquet")
        self.frame.to_csv(self.root / "t.csv", index=False)
        parquet = read_table(self.root / "t.parquet", COLUMNS)
        csv = read_table(self.root / "t.csv", COLUMNS)
        self.assertEqual(list(csv.columns), COLUMNS)  # the others are not read
        self.assertTrue((csv.dtypes == np.float64).all())
        pd.testing.assert_frame_equal(parquet, csv, check_exact=True)

    def test_the_suffix_alone_chooses_and_others_are_refused(self):
        self.frame.to_csv(self.root / "t.CSV", index=False)
        self.assertEqual(len(read_table(self.root / "t.CSV", ["Time"])), 500)
        self.frame.to_csv(self.root / "t.txt", index=False)
        with self.assertRaisesRegex(ValueError, r"\.parquet or \.csv, not '\.txt'"):
            read_table(self.root / "t.txt", ["Time"])
        self.frame.to_parquet(self.root / "parquet.csv")  # never sniffed
        with self.assertRaises(ValueError):
            read_table(self.root / "parquet.csv", ["Time"])

    def test_a_missing_column_is_refused(self):
        path = self._csv("Time,signal\n1,2\n2,3\n")
        with self.assertRaisesRegex(ValueError, r"no column \['Signal'\]"):
            read_table(path, COLUMNS)
        headless = self._csv("1,2\n2,3\n", "headless.csv")
        with self.assertRaisesRegex(ValueError, r"no column \['Time', 'Signal'\]"):
            read_table(headless, COLUMNS)
        self.frame[["Time"]].to_parquet(self.root / "t.parquet")
        with self.assertRaisesRegex(ValueError, r"no column \['Signal'\]"):
            read_table(self.root / "t.parquet", COLUMNS)

    def test_an_empty_or_non_numeric_cell_is_refused(self):
        for body, line in (
            ("1,2\n2,\n", 3),
            ("1,2\n2,abc\n", 3),
            ("1,NaN\n2,3\n", 2),
        ):
            with self.subTest(body=body):
                path = self._csv("Time,Signal\n" + body)
                with self.assertRaisesRegex(ValueError, f"Signal on line {line}"):
                    read_table(path, COLUMNS)
        with self.assertRaises(ValueError):  # a short row: no guessing
            read_table(self._csv("Time,Signal\n1\n2,3\n"), COLUMNS)

    def test_a_utf8_byte_order_mark_and_integers(self):
        path = self.root / "bom.csv"
        path.write_bytes("﻿Time,Signal\n1,2\n2,3\n".encode())
        table = read_table(path, COLUMNS)
        self.assertEqual(table.to_numpy().tolist(), [[1.0, 2.0], [2.0, 3.0]])
        self.assertTrue((table.dtypes == np.float64).all())

    def test_the_span_of_a_csv_or_parquet_table(self):
        self.frame.to_parquet(self.root / "t.parquet")
        self.frame.to_csv(self.root / "t.csv", index=False)
        expected = self.frame["Time"].iloc[-1] - self.frame["Time"].iloc[0]
        for name in ("t.parquet", "t.csv"):
            self.assertAlmostEqual(table_span(self.root / name, "Time"), expected)
        self.assertGreater((self.root / "t.csv").stat().st_size, TAIL)  # the tail only
        self.assertIsNone(table_span(self.root / "t.csv", "Missing"))
        self.assertIsNone(table_span(self._csv("Time\n", "empty.csv"), "Time"))
        self.assertIsNone(table_span(self.root / "absent.csv", "Time"))
        long_row = self._csv("Time,Note\n1," + "x" * (2 * TAIL) + "\n", "long.csv")
        self.assertIsNone(table_span(long_row, "Time"))  # not cheap: no answer


@unittest.skipUnless(HAS_FFMPEG, "needs ffmpeg")
class CsvClipTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _preprocess(self, table: str):
        root = self.root / table
        path = make_dataset(root, groups=(1,), table=table)
        clip_list = load(ClipList, path)
        (clip,) = clip_list.resolve()
        self.assertEqual(clip.timestamps.suffix, f".{table}")
        self.assertEqual(clip.thermistor.suffix, f".{table}")
        (entry,) = preprocess_clips(
            [clip], clip_list.preprocess, root / "cache", workers=1
        )
        return clip, entry

    def test_a_csv_clip_preprocesses_as_its_parquet_twin(self):
        csv_clip, csv_entry = self._preprocess("csv")
        parquet_clip, parquet_entry = self._preprocess("parquet")
        np.testing.assert_array_equal(frame_times(csv_clip), frame_times(parquet_clip))
        for name in ("frame_times", "times", "frames"):
            np.testing.assert_array_equal(
                np.load(getattr(csv_entry, name)), np.load(getattr(parquet_entry, name))
            )
        pd.testing.assert_frame_equal(
            pd.read_parquet(csv_entry.target), pd.read_parquet(parquet_entry.target)
        )


if __name__ == "__main__":
    unittest.main()
