"""Fit a machine-failure alert model and evaluate it on held-out rows."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import median
from urllib.request import urlopen
from zipfile import ZipFile

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score

SOURCE = (
    "https://archive.ics.uci.edu/static/public/601/"
    "ai4i%2B2020%2Bpredictive%2Bmaintenance%2Bdataset.zip"
)
FEATURES = ("air_temperature", "process_temperature", "rpm", "torque", "tool_wear")
COLUMNS = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)
MAX_BYTES = 2_000_000


def load():
    with urlopen(SOURCE, timeout=20) as response:
        payload = response.read(MAX_BYTES + 1)
    if len(payload) > MAX_BYTES:
        raise ValueError("UCI archive exceeded size limit")
    with ZipFile(io.BytesIO(payload)) as archive:
        entry = archive.getinfo("ai4i2020.csv")
        if entry.file_size > MAX_BYTES:
            raise ValueError("UCI file exceeded size limit")
        rows = list(csv.DictReader(io.StringIO(archive.read(entry).decode("utf-8-sig"))))
    readings = [[float(row[column]) for column in COLUMNS] for row in rows]
    labels = [int(row["Machine failure"]) for row in rows]
    return readings, labels, hashlib.sha256(payload).hexdigest()


def transform(readings):
    matrix = []
    for row in readings:
        if len(row) != len(FEATURES) or not all(map(math.isfinite, row)):
            raise ValueError("expected five finite numeric sensor readings")
        air, process, rpm, torque, wear = row
        matrix.append([*row, process - air, rpm * torque, wear * torque])
    return matrix


def threshold_for_budget(probabilities, labels, alert_budget):
    """Select among attainable thresholds with validation alert rate at most the budget."""
    if not 0 < alert_budget <= 1 or not probabilities or len(probabilities) != len(labels):
        raise ValueError("invalid validation scores or alert budget")
    best = (0, 0, math.nextafter(1.0, math.inf))
    positives = 0
    ranked = sorted(zip(probabilities, labels, strict=True), reverse=True)
    for position, (probability, label) in enumerate(ranked, 1):
        positives += label
        if position / len(ranked) > alert_budget:
            break
        if position < len(ranked) and ranked[position][0] == probability:
            continue
        best = max(best, (positives, -position, probability))
    return best[2]


def fit(readings, labels, *, alert_budget=0.08):
    if len(readings) != len(labels) or len(labels) < 30:
        raise ValueError("need at least thirty labeled observations")
    matrix = transform(readings)
    train_end = len(matrix) * 6 // 10
    validation_end = len(matrix) * 8 // 10
    ranges = (labels[:train_end], labels[train_end:validation_end], labels[validation_end:])
    if any(set(partition) != {0, 1} for partition in ranges):
        raise ValueError("each partition must contain both failure classes")
    model = RandomForestClassifier(
        n_estimators=100,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=1,
    )
    model.fit(matrix[:train_end], ranges[0])
    validation = model.predict_proba(matrix[train_end:validation_end])[:, 1].tolist()
    threshold = threshold_for_budget(validation, ranges[1], alert_budget)
    test = model.predict_proba(matrix[validation_end:])[:, 1].tolist()
    alerts = [p >= threshold for p in test]
    medians, deviations = [], []
    for values in zip(*readings[:train_end], strict=True):
        center = median(values)
        medians.append(center)
        deviations.append(median(abs(x - center) for x in values))
    return {
        "model": model,
        "threshold": threshold,
        "medians": medians,
        "deviations": deviations,
        "metrics": {
            "average_precision": average_precision_score(ranges[2], test),
            "failure_prevalence": sum(ranges[2]) / len(test),
            "precision": precision_score(ranges[2], alerts, zero_division=0),
            "recall": recall_score(ranges[2], alerts, zero_division=0),
            "test_alert_rate": sum(alerts) / len(alerts),
            "test_rows": len(test),
        },
    }


def evaluate_reading(artifact, reading):
    comparisons = [reading]
    for i, center in enumerate(artifact["medians"]):
        alternative = list(reading)
        alternative[i] = center
        comparisons.append(alternative)
    probabilities = artifact["model"].predict_proba(transform(comparisons))[:, 1].tolist()
    score = probabilities[0]
    return {
        "failure_score": score,
        "alert": score >= artifact["threshold"],
        "sensor_anomalies": [
            name
            for name, observed, center, mad in zip(
                FEATURES, reading, artifact["medians"], artifact["deviations"], strict=True
            )
            if (abs(observed - center) / (1.4826 * mad) > 4 if mad else observed != center)
        ],
        "score_change_at_median": {
            name: score - replacement
            for name, replacement in zip(FEATURES, probabilities[1:], strict=True)
        },
    }


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alert-budget", type=float, default=0.08)
    args = parser.parse_args()
    readings, labels, fingerprint = load()
    artifact = fit(readings, labels, alert_budget=args.alert_budget)
    artifact["dataset_sha256"] = fingerprint
    joblib.dump(artifact, args.output)
    print(
        json.dumps(
            {
                "source_sha256": fingerprint,
                "threshold": artifact["threshold"],
                **artifact["metrics"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    cli()
