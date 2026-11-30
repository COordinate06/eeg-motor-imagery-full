from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
from hashlib import file_digest
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import mne
from mne.datasets import eegbci
from mne.decoding import CSP
import numpy as np
import scipy
import sklearn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits


SUBJECTS = range(1, 110)
RUNS = (4, 8, 12)
EVENT_IDS = {"T1": 1, "T2": 2}
HAND_NAMES = {1: "left", 2: "right"}
BAND_HZ = (7.0, 30.0)
EPOCH_SECONDS = (1.0, 2.0)
CSP_COMPONENTS = 4
CSP_REGULARIZATION = 0.1
TARGET_SFREQ = 160.0


def preprocess_run(raw):
    native_events, _ = mne.events_from_annotations(raw, event_id=EVENT_IDS)
    events = native_events
    if raw.info["sfreq"] != TARGET_SFREQ:
        raw, events = raw.resample(TARGET_SFREQ, events=native_events, method="polyphase")
    raw.set_eeg_reference("average")
    raw.filter(*BAND_HZ)
    epochs = mne.Epochs(
        raw, events, event_id=EVENT_IDS, tmin=EPOCH_SECONDS[0],
        tmax=EPOCH_SECONDS[1], baseline=None, preload=True,
    )
    return epochs, native_events[epochs.selection, 0], len(native_events)


def load_trials(data_dir, jobs):
    blocks, trials, manifest = [], [], []
    reference_channels = None
    data_dir.mkdir(parents=True, exist_ok=True)
    fetch = partial(eegbci.load_data, runs=list(RUNS), path=data_dir, update_path=False)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        subject_paths = list(pool.map(fetch, SUBJECTS))
    for subject, paths in zip(SUBJECTS, subject_paths, strict=True):
        for run, path in zip(RUNS, paths, strict=True):
            raw = mne.io.read_raw_edf(path, preload=True)
            eegbci.standardize(raw)
            raw.pick("eeg")
            if reference_channels is None:
                reference_channels = raw.ch_names
            if raw.ch_names != reference_channels or len(raw.ch_names) != 64:
                raise ValueError(f"Unexpected channel order or count in {path}")
            native_sfreq = raw.info["sfreq"]
            epochs, native_samples, n_annotations = preprocess_run(raw)
            codes = epochs.events[:, 2]
            if set(codes) != set(HAND_NAMES):
                raise ValueError(f"Both task labels must survive epoching in {path}")
            samples = epochs.get_data()
            channel_samples = samples.transpose(1, 0, 2).reshape(64, -1)
            eeg_rank = int(np.linalg.matrix_rank(
                channel_samples @ channel_samples.T, hermitian=True
            ))
            blocks.append(samples)
            trials.extend(
                {"subject": subject, "run": run, "event_sample": int(sample), "label": int(code)}
                for sample, code in zip(native_samples, codes, strict=True)
            )
            with Path(path).open("rb") as stream:
                sha256 = file_digest(stream, "sha256").hexdigest()
            manifest.append({
                "subject": subject, "run": run, "file": Path(path).name, "sha256": sha256,
                "original_sampling_hz": native_sfreq, "analysis_sampling_hz": TARGET_SFREQ,
                "eeg_rank": eeg_rank, "n_annotations": n_annotations, "n_trials": len(codes),
                "n_left": int(np.count_nonzero(codes == 1)),
                "n_right": int(np.count_nonzero(codes == 2)),
            })
        if subject % 10 == 0 or subject == SUBJECTS[-1]:
            print(f"Loaded {subject} participants", flush=True)
    return np.concatenate(blocks), trials, manifest


def within_subject_splits(subject_ids, run_ids):
    for subject in np.unique(subject_ids):
        person = subject_ids == subject
        for run in np.unique(run_ids[person]):
            yield (
                subject, run,
                np.flatnonzero(person & (run_ids != run)),
                np.flatnonzero(person & (run_ids == run)),
            )


def cross_subject_splits(subject_ids):
    for subject in np.unique(subject_ids):
        yield (
            subject,
            np.flatnonzero(subject_ids != subject),
            np.flatnonzero(subject_ids == subject),
        )


def fit_fold(X, y, protocol, full_rank_trials, split):
    *held_out, train, test = split
    # A rank-63 run spans the average-reference subspace. Check only
    # training runs before using that known rank to skip rank estimation.
    rank = None
    if full_rank_trials is not None and np.any(full_rank_trials[train]):
        rank = {"eeg": X.shape[1] - 1}
    model = make_pipeline(
        CSP(n_components=CSP_COMPONENTS, reg=CSP_REGULARIZATION, log=True, rank=rank),
        LinearDiscriminantAnalysis(),
    )
    model.fit(X[train], y[train])
    predicted = model.predict(X[test])
    fold = {
        "protocol": protocol,
        "held_out_subject": int(held_out[0]),
        "held_out_run": int(held_out[1]) if len(held_out) == 2 else "",
        "n_train_trials": len(train),
        "n_test_trials": len(test),
        "balanced_accuracy": float(balanced_accuracy_score(y[test], predicted)),
    }
    return test, predicted, fold


def predict_folds(X, y, splits, protocol, *, full_rank_trials=None, jobs=1):
    predictions = np.zeros_like(y)
    folds = []
    fitting = partial(fit_fold, X, y, protocol, full_rank_trials)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for test, predicted, fold in pool.map(fitting, splits):
            predictions[test] = predicted
            folds.append(fold)
            if len(folds) % 25 == 0:
                print(f"{protocol}: completed {len(folds)} folds", flush=True)
    if np.any(predictions == 0):
        raise RuntimeError(f"Incomplete out-of-fold predictions for {protocol}")
    return predictions, folds


def score_runs(y, within, cross, subject_ids, run_ids):
    rows = []
    for subject, run, _, test in within_subject_splits(subject_ids, run_ids):
        actual = y[test]
        rows.append({
            "subject": int(subject), "run": int(run), "n_trials": len(test),
            "n_left": int(np.count_nonzero(actual == 1)),
            "n_right": int(np.count_nonzero(actual == 2)),
            "within_balanced_accuracy": float(balanced_accuracy_score(actual, within[test])),
            "cross_balanced_accuracy": float(balanced_accuracy_score(actual, cross[test])),
        })
    return rows


def summarize_participants(run_scores):
    participants = []
    for subject in SUBJECTS:
        runs = [row for row in run_scores if row["subject"] == subject]
        within = float(np.mean([row["within_balanced_accuracy"] for row in runs]))
        cross = float(np.mean([row["cross_balanced_accuracy"] for row in runs]))
        participants.append({
            "subject": subject,
            "n_trials": sum(row["n_trials"] for row in runs),
            "within_balanced_accuracy": within,
            "cross_balanced_accuracy": cross,
            "cross_minus_within": cross - within,
        })
    return participants


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(path, run_scores, participants):
    within_color, cross_color, neutral = "#096C6B", "#B7482B", "#BCC7CB"
    example = [row for row in run_scores if row["subject"] == 1]
    fig, (pilot_ax, cohort_ax) = plt.subplots(
        1, 2, figsize=(11, 5.3), layout="constrained", width_ratios=(1, 1.5),
    )
    fig.suptitle("Left vs right motor imagery decoding", fontsize=17, fontweight="bold")
    for ax in (pilot_ax, cohort_ax):
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)

    names = [f"R{row['run']:02d}" for row in example]
    heights = [row["within_balanced_accuracy"] for row in example]
    bars = pilot_ax.bar(names, heights, width=0.52, color=within_color, zorder=2)
    pilot_ax.bar_label(bars, labels=[f"{score:.1%}" for score in heights], padding=5)
    pilot_ax.axhline(0.5, color="#5E6972", linestyle="--", linewidth=1)
    pilot_ax.set(title="A   S001: held-out runs", ylabel="Balanced accuracy", ylim=(0, 1.08))
    pilot_ax.set_yticks(np.arange(0, 1.01, 0.2))
    pilot_ax.yaxis.set_major_formatter(PercentFormatter(1))
    pilot_ax.grid(axis="y", color="#E6EBED")

    within = [row["within_balanced_accuracy"] for row in participants]
    cross = [row["cross_balanced_accuracy"] for row in participants]
    low = min(0.3, min(within + cross) - 0.035)
    cohort_ax.plot([low, 1], [low, 1], color=neutral, lw=1.4, label="Equal scores")
    cohort_ax.axvline(0.5, color="#5E6972", linestyle="--", linewidth=1, label="50% reference")
    cohort_ax.axhline(0.5, color="#5E6972", linestyle="--", linewidth=1)
    cohort_ax.scatter(within, cross, color=within_color, s=24, alpha=0.58,
                      edgecolors="none", zorder=3)
    cohort_ax.scatter(np.mean(within), np.mean(cross), color=cross_color, marker="D",
                      s=56, edgecolors="white", linewidths=0.7, zorder=4, label="Cohort mean")
    cohort_ax.set(title=f"B   Paired scores for {len(participants)} participants",
                  xlabel="Within-subject balanced accuracy", ylabel="Cross-subject balanced accuracy",
                  xlim=(low, 1.0), ylim=(low, 1.0), aspect="equal")
    cohort_ax.xaxis.set_major_formatter(PercentFormatter(1))
    cohort_ax.yaxis.set_major_formatter(PercentFormatter(1))
    cohort_ax.grid(color="#E6EBED")
    cohort_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False, ncol=3)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run_analysis(data_dir, output_dir, jobs=2):
    if jobs < 1:
        raise ValueError("jobs must be positive")
    mne.set_log_level("WARNING")
    X, trials, manifest = load_trials(data_dir, jobs)
    y = np.array([row["label"] for row in trials])
    subject_ids = np.array([row["subject"] for row in trials])
    run_ids = np.array([row["run"] for row in trials])
    rank_by_run = {(row["subject"], row["run"]): row["eeg_rank"] for row in manifest}
    full_rank_trials = np.array([
        rank_by_run[row["subject"], row["run"]] == X.shape[1] - 1 for row in trials
    ])
    with threadpool_limits(limits=1):
        within, within_folds = predict_folds(
            X, y, within_subject_splits(subject_ids, run_ids), "within_subject", jobs=jobs
        )
        cross, cross_folds = predict_folds(
            X, y, cross_subject_splits(subject_ids), "cross_subject",
            full_rank_trials=full_rank_trials, jobs=jobs
        )
    run_scores = score_runs(y, within, cross, subject_ids, run_ids)
    participants = summarize_participants(run_scores)
    trial_predictions = [
        {
            "subject": row["subject"], "run": row["run"], "event_sample": row["event_sample"],
            "actual": HAND_NAMES[row["label"]],
            "within_prediction": HAND_NAMES[within_code],
            "cross_prediction": HAND_NAMES[cross_code],
        }
        for row, within_code, cross_code in zip(trials, within, cross, strict=True)
    ]
    summary = {
        "dataset": "PhysioNet EEGMMIDB v1.0.0",
        "subjects": list(SUBJECTS),
        "runs": list(RUNS),
        "shape": list(X.shape),
        "event_labels": {"T1": "left", "T2": "right"},
        "preprocessing": {
            "band_hz": BAND_HZ, "epoch_seconds": EPOCH_SECONDS, "reference": "average",
            "sampling_hz": TARGET_SFREQ, "resampling": "polyphase with aligned events",
        },
        "classifier": {
            "csp_components": CSP_COMPONENTS, "csp_reg": CSP_REGULARIZATION,
            "cross_csp_rank_rule": "CAR rank if a training run spans the subspace; otherwise inferred",
            "model": "LDA",
        },
        "within_mean": float(np.mean([row["within_balanced_accuracy"] for row in participants])),
        "cross_mean": float(np.mean([row["cross_balanced_accuracy"] for row in participants])),
        "cross_minus_within_mean": float(np.mean([row["cross_minus_within"] for row in participants])),
        "confusion_label_order": ["left", "right"],
        "within_confusion": confusion_matrix(y, within, labels=[1, 2]).tolist(),
        "cross_confusion": confusion_matrix(y, cross, labels=[1, 2]).tolist(),
        "versions": {
            "python": platform.python_version(), "mne": mne.__version__, "numpy": np.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for stem, rows in [
        ("data_manifest", manifest), ("trial_predictions", trial_predictions),
        ("fold_scores", within_folds + cross_folds), ("run_scores", run_scores),
        ("participant_scores", participants),
    ]:
        write_csv(output_dir / f"{stem}.csv", rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot_results(output_dir / "decoding_results.png", run_scores, participants)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the EEGMMIDB left vs right motor imagery study.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="EDF download cache")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="CSV, JSON and figure outputs")
    parser.add_argument("--jobs", type=int, default=2, help="Concurrent downloads and model fits")
    args = parser.parse_args()
    run_analysis(args.data_dir.resolve(), args.output_dir.resolve(), jobs=args.jobs)
