import unittest

import numpy as np
import pandas as pd

from src.split import make_split_data, split_records_train_val_test


def meta(records_per_person, beats=3):
    rows = []
    for label, count in enumerate(records_per_person):
        for r in range(count):
            rows += [{"label": label, "person_name": f"Person_{label:02d}", "record_name": f"rec_{r + 1}"}] * beats
    return pd.DataFrame(rows)


class RecordSplitTest(unittest.TestCase):
    def setUp(self):
        self.meta = meta([1, 2, 3, 5, 10])
        self.train, self.val, self.test = split_records_train_val_test(self.meta)

    def test_record_belongs_to_exactly_one_split(self):
        self.assertFalse(self.train & self.val or self.train & self.test or self.val & self.test)
        every = set(zip(self.meta["label"], self.meta["record_name"]))
        self.assertEqual(every, self.train | self.val | self.test)

    def test_person_with_one_record_is_only_in_train(self):
        self.assertEqual({(0, "rec_1")}, {key for key in self.train if key[0] == 0})
        self.assertFalse([key for key in self.val | self.test if key[0] == 0])

    def test_person_with_two_or_more_records_is_in_train_and_test(self):
        for label in (1, 2, 3, 4):
            with self.subTest(label=label):
                self.assertTrue([key for key in self.train if key[0] == label])
                self.assertTrue([key for key in self.test if key[0] == label])

    def test_same_seed_gives_same_split(self):
        self.assertEqual((self.train, self.val, self.test), split_records_train_val_test(self.meta))

    def test_beats_of_one_record_never_cross_splits(self):
        X = np.arange(len(self.meta) * 4, dtype=np.float32).reshape(len(self.meta), 4)
        data = make_split_data(X, self.meta["label"].to_numpy(), self.meta)
        keys = [set(zip(data[f"meta_{s}"]["label"], data[f"meta_{s}"]["record_name"])) for s in ("train", "val", "test")]
        self.assertFalse(keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2])
        self.assertEqual(len(X), sum(len(data[f"X_{s}"]) for s in ("train", "val", "test")))


if __name__ == "__main__":
    unittest.main()
