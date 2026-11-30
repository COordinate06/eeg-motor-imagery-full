import unittest

import mne
import numpy as np

from run_analysis import cross_subject_splits, preprocess_run, score_runs, within_subject_splits


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.subjects = np.repeat([1, 2], 6)
        self.runs = np.tile(np.repeat([4, 8, 12], 2), 2)

    def test_within_subject_holds_out_the_entire_target_run(self):
        folds = list(within_subject_splits(self.subjects, self.runs))
        self.assertEqual(len(folds), 6)
        subject, run, train, test = folds[1]
        self.assertEqual((subject, run), (1, 8))
        np.testing.assert_array_equal(train, [0, 1, 4, 5])
        np.testing.assert_array_equal(test, [2, 3])
        np.testing.assert_array_equal(
            np.sort(np.concatenate([fold[3] for fold in folds])), np.arange(12)
        )

    def test_cross_subject_holds_out_every_trial_from_the_target_person(self):
        folds = list(cross_subject_splits(self.subjects))
        self.assertEqual(len(folds), 2)
        subject, train, test = folds[0]
        self.assertEqual(subject, 1)
        np.testing.assert_array_equal(train, [6, 7, 8, 9, 10, 11])
        np.testing.assert_array_equal(test, [0, 1, 2, 3, 4, 5])
        np.testing.assert_array_equal(
            np.sort(np.concatenate([fold[2] for fold in folds])), np.arange(12)
        )


class ScoringTests(unittest.TestCase):
    def test_both_models_are_scored_on_identical_trials_in_each_run(self):
        rows = score_runs(
            np.array([1, 1, 2, 1, 1, 2]),
            np.array([1, 1, 1, 1, 2, 2]),
            np.array([1, 2, 2, 2, 2, 2]),
            np.repeat(1, 6),
            np.repeat([4, 8], 3),
        )
        self.assertEqual([row["run"] for row in rows], [4, 8])
        self.assertEqual(rows[0]["n_left"], 2)
        self.assertEqual(rows[0]["n_right"], 1)
        self.assertEqual(rows[0]["within_balanced_accuracy"], 0.5)
        self.assertEqual(rows[0]["cross_balanced_accuracy"], 0.75)
        self.assertEqual(rows[1]["within_balanced_accuracy"], 0.75)
        self.assertEqual(rows[1]["cross_balanced_accuracy"], 0.5)


class PreprocessingTests(unittest.TestCase):
    def test_resampling_keeps_native_event_ids_and_produces_161_samples(self):
        rng = np.random.default_rng(11)
        for rate in (128, 160):
            with self.subTest(rate=rate):
                raw = mne.io.RawArray(
                    rng.normal(scale=1e-6, size=(2, rate * 12)),
                    mne.create_info(["C3", "C4"], rate, ch_types="eeg"), verbose="ERROR",
                )
                raw.set_annotations(mne.Annotations([2.0, 6.0], [3.0, 3.0], ["T1", "T2"]))
                epochs, native_samples, n_annotations = preprocess_run(raw)
                self.assertEqual(epochs.get_data().shape, (2, 2, 161))
                self.assertEqual(n_annotations, 2)
                np.testing.assert_array_equal(native_samples, [2 * rate, 6 * rate])
                np.testing.assert_array_equal(epochs.events[:, 0], [320, 960])
                np.testing.assert_array_equal(epochs.events[:, 2], [1, 2])


if __name__ == "__main__":
    mne.set_log_level("ERROR")
    unittest.main()
