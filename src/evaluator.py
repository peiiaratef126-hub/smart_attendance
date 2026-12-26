"""Biometric evaluation engine: Confusion Matrix, Accuracy, FAR, FRR, and EER curve."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import face_recognition
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from src import ENCODINGS_PKL_PATH, EVALUATION_DIR, TEST_DATASET_DIR
from src.encoder import (
    SUPPORTED_IMAGE_EXTENSIONS,
    FaceEncoder,
    load_encodings_database,
)

# Use non-interactive backend so plotting works cleanly in Streamlit and CLI headless runs.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


IMPOSTOR_PREFIXES = {"unknown", "impostor", "unregistered", "stranger", "anon"}


@dataclass
class ProbeSample:
    """Single labeled evaluation sample discovered in test_dataset."""

    image_path: Path
    true_label: str  # student_id for genuine samples, "NOT REGISTERED" for impostors
    is_genuine: bool


@dataclass
class EvaluationReport:
    """Complete biometric verification and classification evaluation results."""

    threshold: float
    total_images: int = 0
    evaluated_samples: int = 0
    failed_face_detections: list[dict[str, str]] = field(default_factory=list)
    genuine_count: int = 0
    impostor_count: int = 0
    true_accepts: int = 0
    false_accepts: int = 0
    true_rejects: int = 0
    false_rejects: int = 0
    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    identification_accuracy: float = 0.0
    far: float = 0.0
    frr: float = 0.0
    eer: float | None = None
    eer_threshold: float | None = None
    binary_confusion_matrix: list[list[int]] = field(default_factory=list)
    multiclass_labels: list[str] = field(default_factory=list)
    multiclass_confusion_matrix: list[list[int]] = field(default_factory=list)
    far_frr_curve_path: str = ""
    confusion_matrix_path: str = ""
    details_csv_path: str = ""
    summary_json_path: str = ""
    sample_results: list[dict[str, Any]] = field(default_factory=list)
    threshold_sweep: list[dict[str, float]] = field(default_factory=list)


def discover_test_samples(
    test_dir: Path,
    enrolled_student_ids: set[str],
) -> list[ProbeSample]:
    """Discover labeled genuine and impostor images in test_dataset.

    Supported layouts:
    1. Subdirectories:
       - test_dataset/impostor/*.jpg or test_dataset/unknown/*.jpg -> impostor
       - test_dataset/genuine/<student_id>_*.jpg -> genuine (<student_id>)
       - test_dataset/<student_id>/*.jpg -> genuine (<student_id>)
    2. Flat files:
       - test_dataset/<student_id>_<name>.jpg -> genuine if <student_id> in enrolled_student_ids
       - test_dataset/impostor_*.jpg or unknown_*.jpg -> impostor
    """
    if not test_dir.exists():
        return []

    samples: list[ProbeSample] = []
    image_paths = sorted(
        p
        for p in test_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )

    for path in image_paths:
        rel_parts = path.relative_to(test_dir).parts
        parent_name = rel_parts[0].lower() if len(rel_parts) > 1 else ""
        stem = path.stem.strip()
        prefix = stem.split("_", 1)[0].strip()

        if parent_name in IMPOSTOR_PREFIXES or prefix.lower() in IMPOSTOR_PREFIXES:
            samples.append(ProbeSample(image_path=path, true_label="NOT REGISTERED", is_genuine=False))
            continue

        if parent_name in enrolled_student_ids:
            samples.append(ProbeSample(image_path=path, true_label=parent_name, is_genuine=True))
            continue

        if prefix in enrolled_student_ids:
            samples.append(ProbeSample(image_path=path, true_label=prefix, is_genuine=True))
            continue

        # Fallback: if placed under 'genuine/' with unknown prefix, keep prefix; else treat as impostor.
        if parent_name == "genuine":
            samples.append(ProbeSample(image_path=path, true_label=prefix, is_genuine=True))
        else:
            samples.append(ProbeSample(image_path=path, true_label="NOT REGISTERED", is_genuine=False))

    return samples


class BiometricEvaluator:
    """Computes Confusion Matrix, Accuracy, FAR, FRR, and EER plots for the attendance model."""

    def __init__(
        self,
        encodings_pkl_path: Path = ENCODINGS_PKL_PATH,
        test_dataset_dir: Path = TEST_DATASET_DIR,
        evaluation_dir: Path = EVALUATION_DIR,
        detection_model: str = "hog",
        encoding_model: str = "large",
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid: tuple[int, int] = (8, 8),
    ) -> None:
        self.encodings_pkl_path = Path(encodings_pkl_path)
        self.test_dataset_dir = Path(test_dataset_dir)
        self.evaluation_dir = Path(evaluation_dir)
        self.encoder = FaceEncoder(
            clip_limit=clahe_clip_limit,
            tile_grid_size=clahe_tile_grid,
            detection_model=detection_model,
            encoding_model=encoding_model,
        )

    def _load_reference_vectors(self) -> tuple[np.ndarray, list[str]]:
        db = load_encodings_database(self.encodings_pkl_path)
        records = db.get("records", [])
        vectors: list[np.ndarray] = []
        student_ids: list[str] = []
        for rec in records:
            vec = np.asarray(rec.get("encoding"), dtype=np.float64)
            if vec.shape == (128,):
                vectors.append(vec)
                student_ids.append(str(rec["student_id"]))
        if not vectors:
            raise ValueError(
                f"No enrolled embeddings found in {self.encodings_pkl_path}. Run enrollment encoding first."
            )
        return np.vstack(vectors), student_ids

    @staticmethod
    def _compute_eer(
        thresholds: np.ndarray,
        fars: np.ndarray,
        frrs: np.ndarray,
    ) -> tuple[float | None, float | None]:
        """Estimate Equal Error Rate (EER) and threshold via linear interpolation."""
        if len(thresholds) == 0:
            return None, None
        diff = fars - frrs
        for idx in range(len(diff) - 1):
            d0, d1 = float(diff[idx]), float(diff[idx + 1])
            if d0 == 0.0:
                return float((fars[idx] + frrs[idx]) / 2.0), float(thresholds[idx])
            if (d0 < 0.0 < d1) or (d0 > 0.0 > d1):
                alpha = abs(d0) / max(1e-12, abs(d0) + abs(d1))
                eer_thr = float(thresholds[idx] + alpha * (thresholds[idx + 1] - thresholds[idx]))
                eer_far = float(fars[idx] + alpha * (fars[idx + 1] - fars[idx]))
                eer_frr = float(frrs[idx] + alpha * (frrs[idx + 1] - frrs[idx]))
                return (eer_far + eer_frr) / 2.0, eer_thr

        best_idx = int(np.argmin(np.abs(diff)))
        return float((fars[best_idx] + frrs[best_idx]) / 2.0), float(thresholds[best_idx])

    def evaluate(
        self,
        threshold: float = 0.50,
        threshold_min: float = 0.10,
        threshold_max: float = 1.00,
        threshold_steps: int = 181,
    ) -> EvaluationReport:
        """Evaluate test_dataset against enrolled 128-d embeddings and generate visual artifacts."""
        known_matrix, known_ids = self._load_reference_vectors()
        enrolled_id_set = set(known_ids)
        samples = discover_test_samples(self.test_dataset_dir, enrolled_id_set)

        if not samples:
            raise ValueError(
                f"No test images found in {self.test_dataset_dir}. "
                "Add labeled genuine (<student_id>_*.jpg) and impostor (impostor_*.jpg) images."
            )

        self.evaluation_dir.mkdir(parents=True, exist_ok=True)
        report = EvaluationReport(threshold=float(threshold), total_images=len(samples))

        sample_rows: list[dict[str, Any]] = []
        for sample in samples:
            bgr = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
            if bgr is None:
                report.failed_face_detections.append(
                    {"file": sample.image_path.name, "reason": "Unreadable image file."}
                )
                continue

            embedding, _, _ = self.encoder.extract_embedding(bgr, apply_clahe=True)
            if embedding is None:
                report.failed_face_detections.append(
                    {"file": sample.image_path.name, "reason": "No face detected in probe image."}
                )
                continue

            distances = face_recognition.face_distance(known_matrix, embedding)
            best_idx = int(np.argmin(distances))
            min_dist = float(distances[best_idx])
            best_id = known_ids[best_idx]

            # Distance to the genuine identity specifically (used for pure verification FRR curve).
            if sample.is_genuine:
                same_id_dists = [
                    float(distances[i])
                    for i, sid in enumerate(known_ids)
                    if sid == sample.true_label
                ]
                genuine_dist = min(same_id_dists) if same_id_dists else min_dist
            else:
                genuine_dist = None

            accepted = min_dist <= report.threshold
            pred_label = best_id if accepted else "NOT REGISTERED"

            sample_rows.append(
                {
                    "file": sample.image_path.name,
                    "is_genuine": sample.is_genuine,
                    "true_label": sample.true_label,
                    "pred_label": pred_label,
                    "closest_id": best_id,
                    "min_distance": round(min_dist, 6),
                    "genuine_distance": round(genuine_dist, 6) if genuine_dist is not None else np.nan,
                    "accepted": accepted,
                    "correct_identity": (pred_label == sample.true_label),
                }
            )

        if not sample_rows:
            raise ValueError("Face detection failed on all images in test_dataset.")

        df = pd.DataFrame(sample_rows)
        report.evaluated_samples = len(df)
        report.sample_results = sample_rows

        y_true_bin = df["is_genuine"].astype(int).to_numpy()
        # In attendance verification, a genuine sample matched to the wrong student is NOT a True Accept.
        y_pred_bin = np.array(
            [
                1
                if (row["accepted"] and (not row["is_genuine"] or row["closest_id"] == row["true_label"]))
                else 0
                for row in sample_rows
            ],
            dtype=int,
        )

        cm_bin = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1])
        tn, fp, fn, tp = (int(cm_bin[0, 0]), int(cm_bin[0, 1]), int(cm_bin[1, 0]), int(cm_bin[1, 1]))
        report.binary_confusion_matrix = cm_bin.tolist()
        report.true_rejects = tn
        report.false_accepts = fp
        report.false_rejects = fn
        report.true_accepts = tp
        report.genuine_count = int((y_true_bin == 1).sum())
        report.impostor_count = int((y_true_bin == 0).sum())

        report.accuracy = float(accuracy_score(y_true_bin, y_pred_bin))
        report.precision = float(precision_score(y_true_bin, y_pred_bin, zero_division=0))
        report.recall = float(recall_score(y_true_bin, y_pred_bin, zero_division=0))
        report.f1 = float(f1_score(y_true_bin, y_pred_bin, zero_division=0))
        report.identification_accuracy = float(df["correct_identity"].mean())

        report.far = float(fp / report.impostor_count) if report.impostor_count > 0 else 0.0
        report.frr = float(fn / report.genuine_count) if report.genuine_count > 0 else 0.0

        # Multi-class confusion matrix across student IDs + NOT REGISTERED.
        mc_labels = sorted({row["true_label"] for row in sample_rows} | {row["pred_label"] for row in sample_rows})
        if "NOT REGISTERED" in mc_labels:
            mc_labels = [lbl for lbl in mc_labels if lbl != "NOT REGISTERED"] + ["NOT REGISTERED"]
        cm_mc = confusion_matrix(
            [row["true_label"] for row in sample_rows],
            [row["pred_label"] for row in sample_rows],
            labels=mc_labels,
        )
        report.multiclass_labels = mc_labels
        report.multiclass_confusion_matrix = cm_mc.tolist()

        # Sweep thresholds for FAR, FRR, and EER curve.
        thresholds = np.linspace(threshold_min, threshold_max, threshold_steps)
        fars: list[float] = []
        frrs: list[float] = []
        sweep_records: list[dict[str, float]] = []

        genuine_rows = [row for row in sample_rows if row["is_genuine"]]
        impostor_rows = [row for row in sample_rows if not row["is_genuine"]]

        for thr in thresholds:
            t_val = float(thr)
            fa_t = sum(1 for r in impostor_rows if r["min_distance"] <= t_val)
            fr_t = sum(
                1
                for r in genuine_rows
                if (r["min_distance"] > t_val or r["closest_id"] != r["true_label"])
            )
            far_t = fa_t / len(impostor_rows) if impostor_rows else 0.0
            frr_t = fr_t / len(genuine_rows) if genuine_rows else 0.0
            fars.append(far_t)
            frrs.append(frr_t)
            sweep_records.append({"threshold": round(t_val, 4), "far": far_t, "frr": frr_t})

        far_arr = np.asarray(fars, dtype=np.float64)
        frr_arr = np.asarray(frrs, dtype=np.float64)
        if genuine_rows and impostor_rows:
            eer_val, eer_thr = self._compute_eer(thresholds, far_arr, frr_arr)
        else:
            eer_val, eer_thr = None, None
        report.eer = eer_val
        report.eer_threshold = eer_thr
        report.threshold_sweep = sweep_records

        # Persist plots, CSV details, and JSON summary.
        far_frr_path = self.evaluation_dir / "far_frr_eer_curve.png"
        cm_path = self.evaluation_dir / "confusion_matrix.png"
        details_path = self.evaluation_dir / "evaluation_details.csv"
        summary_path = self.evaluation_dir / "metrics_summary.json"

        self._plot_far_frr_eer(
            thresholds=thresholds,
            fars=far_arr,
            frrs=frr_arr,
            operating_threshold=report.threshold,
            eer=eer_val,
            eer_threshold=eer_thr,
            genuine_dists=[r["min_distance"] for r in genuine_rows],
            impostor_dists=[r["min_distance"] for r in impostor_rows],
            out_path=far_frr_path,
        )
        self._plot_confusion_matrices(
            binary_cm=cm_bin,
            multiclass_cm=cm_mc,
            multiclass_labels=mc_labels,
            accuracy=report.accuracy,
            out_path=cm_path,
        )

        tmp_csv = details_path.with_suffix(".csv.tmp")
        df.to_csv(tmp_csv, index=False)
        os.replace(tmp_csv, details_path)

        summary_payload = {
            "evaluated_at": datetime.now().isoformat(timespec="seconds"),
            "threshold": report.threshold,
            "total_images": report.total_images,
            "evaluated_samples": report.evaluated_samples,
            "genuine_count": report.genuine_count,
            "impostor_count": report.impostor_count,
            "true_accepts": report.true_accepts,
            "false_accepts": report.false_accepts,
            "true_rejects": report.true_rejects,
            "false_rejects": report.false_rejects,
            "accuracy": round(report.accuracy, 6),
            "precision": round(report.precision, 6),
            "recall": round(report.recall, 6),
            "f1": round(report.f1, 6),
            "identification_accuracy": round(report.identification_accuracy, 6),
            "far": round(report.far, 6),
            "frr": round(report.frr, 6),
            "eer": round(report.eer, 6) if report.eer is not None else None,
            "eer_threshold": round(report.eer_threshold, 6) if report.eer_threshold is not None else None,
            "binary_confusion_matrix": report.binary_confusion_matrix,
            "multiclass_labels": report.multiclass_labels,
            "multiclass_confusion_matrix": report.multiclass_confusion_matrix,
            "failed_face_detections": report.failed_face_detections,
        }
        tmp_json = summary_path.with_suffix(".json.tmp")
        with open(tmp_json, "w", encoding="utf-8") as fh:
            json.dump(summary_payload, fh, indent=4)
            fh.write("\n")
        os.replace(tmp_json, summary_path)

        report.far_frr_curve_path = str(far_frr_path)
        report.confusion_matrix_path = str(cm_path)
        report.details_csv_path = str(details_path)
        report.summary_json_path = str(summary_path)
        return report

    @staticmethod
    def _plot_far_frr_eer(
        thresholds: np.ndarray,
        fars: np.ndarray,
        frrs: np.ndarray,
        operating_threshold: float,
        eer: float | None,
        eer_threshold: float | None,
        genuine_dists: list[float],
        impostor_dists: list[float],
        out_path: Path,
    ) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

        ax1 = axes[0]
        ax1.plot(thresholds, fars * 100.0, label="FAR (False Accept Rate)", color="#d62728", linewidth=2.0)
        ax1.plot(thresholds, frrs * 100.0, label="FRR (False Reject Rate)", color="#1f77b4", linewidth=2.0)
        ax1.axvline(
            operating_threshold,
            color="#2ca02c",
            linestyle="--",
            linewidth=1.5,
            label=f"Operating Threshold ({operating_threshold:.2f})",
        )
        if eer is not None and eer_threshold is not None:
            ax1.scatter([eer_threshold], [eer * 100.0], color="#9467bd", s=65, zorder=5)
            ax1.annotate(
                f"EER = {eer * 100.0:.2f}%\n(@ thr={eer_threshold:.3f})",
                xy=(eer_threshold, eer * 100.0),
                xytext=(min(0.82, eer_threshold + 0.08), min(85.0, eer * 100.0 + 14.0)),
                arrowprops={"arrowstyle": "->", "color": "#9467bd"},
                fontsize=9,
                fontweight="bold",
                color="#4b0082",
            )
        ax1.set_title("FAR / FRR Tradeoff & Equal Error Rate (EER)")
        ax1.set_xlabel("Euclidean Distance Threshold")
        ax1.set_ylabel("Error Rate (%)")
        ax1.set_ylim(-2, 105)
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend(loc="best", fontsize=8.5)

        ax2 = axes[1]
        if genuine_dists:
            ax2.hist(
                genuine_dists,
                bins=min(20, max(5, len(genuine_dists))),
                alpha=0.65,
                color="#1f77b4",
                label=f"Genuine (n={len(genuine_dists)})",
            )
        if impostor_dists:
            ax2.hist(
                impostor_dists,
                bins=min(20, max(5, len(impostor_dists))),
                alpha=0.65,
                color="#d62728",
                label=f"Impostor (n={len(impostor_dists)})",
            )
        ax2.axvline(
            operating_threshold,
            color="#2ca02c",
            linestyle="--",
            linewidth=1.5,
            label=f"Threshold ({operating_threshold:.2f})",
        )
        ax2.set_title("128-d Euclidean Distance Distribution")
        ax2.set_xlabel("Minimum Distance to Enrolled Database")
        ax2.set_ylabel("Sample Count")
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend(loc="best", fontsize=8.5)

        fig.tight_layout()
        tmp_path = out_path.with_suffix(".png.tmp")
        fig.savefig(tmp_path, format="png")
        plt.close(fig)
        os.replace(tmp_path, out_path)

    @staticmethod
    def _plot_confusion_matrices(
        binary_cm: np.ndarray,
        multiclass_cm: np.ndarray,
        multiclass_labels: list[str],
        accuracy: float,
        out_path: Path,
    ) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

        def _render_cm(ax: plt.Axes, matrix: np.ndarray, labels: list[str], title: str) -> None:
            im = ax.imshow(matrix, interpolation="nearest", cmap=plt.cm.Blues)
            ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set(
                xticks=np.arange(len(labels)),
                yticks=np.arange(len(labels)),
                xticklabels=labels,
                yticklabels=labels,
                title=title,
                ylabel="True Label",
                xlabel="Predicted Label",
            )
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
            thresh = matrix.max() / 2.0 if matrix.size else 0.0
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    val = int(matrix[i, j])
                    ax.text(
                        j,
                        i,
                        str(val),
                        ha="center",
                        va="center",
                        color="white" if val > thresh else "black",
                        fontweight="bold",
                    )

        _render_cm(
            axes[0],
            binary_cm,
            ["NOT REGISTERED", "PRESENT (Genuine)"],
            f"Binary Verification Confusion Matrix (Acc: {accuracy * 100.0:.1f}%)",
        )
        _render_cm(
            axes[1],
            multiclass_cm,
            multiclass_labels,
            "Multi-Class Identity Confusion Matrix",
        )

        fig.tight_layout()
        tmp_path = out_path.with_suffix(".png.tmp")
        fig.savefig(tmp_path, format="png")
        plt.close(fig)
        os.replace(tmp_path, out_path)
