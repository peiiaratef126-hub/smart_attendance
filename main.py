"""CLI entrypoint for the Pattern Recognition Student Attendance System."""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import cv2

# Ensure project root is importable when invoked from outside smart_attendance/.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import (  # noqa: E402
    ATTENDANCE_LOGS_DIR,
    ENCODINGS_PKL_PATH,
    EVALUATION_DIR,
    RAW_STUDENTS_DIR,
    STUDENTS_JSON_PATH,
    TEST_DATASET_DIR,
)
from src.encoder import (  # noqa: E402
    FaceEncoder,
    load_encodings_database,
    load_students_roster,
    save_students_roster,
)
from src.evaluator import BiometricEvaluator  # noqa: E402
from src.recognizer import AttendanceRecognizer  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="smart_attendance",
        description="Local Pattern Recognition Student Attendance System (Fedora V4L2 + CLAHE + 128-d ResNet + EAR Liveness)",
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--encode",
        action="store_true",
        help="Preprocess raw student photos with CLAHE and build data/encodings.pkl.",
    )
    action.add_argument(
        "--recognize",
        action="store_true",
        help="Run live webcam attendance capture using the Linux V4L2 backend.",
    )
    action.add_argument(
        "--verify-image",
        type=Path,
        metavar="IMAGE_PATH",
        help="Run face classification on a single static image (no liveness blink required).",
    )
    action.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate data/test_dataset and generate FAR/FRR/EER and confusion matrix plots.",
    )
    action.add_argument(
        "--status",
        action="store_true",
        help="Show roster, encoded embeddings summary, and today's attendance log.",
    )
    action.add_argument(
        "--add-student",
        nargs=2,
        metavar=("STUDENT_ID", "NAME"),
        help="Register or update a student in data/students.json.",
    )

    parser.add_argument(
        "--course",
        default="Pattern Recognition",
        help="Course name used with --add-student or --auto-register (default: 'Pattern Recognition').",
    )
    parser.add_argument(
        "--auto-register",
        action="store_true",
        help="Automatically register student IDs parsed from filenames during --encode.",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="V4L2 camera device index (/dev/video<N>, default: 0).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Euclidean distance threshold for face matching (default: 0.50).",
    )
    parser.add_argument(
        "--clip-limit",
        type=float,
        default=2.0,
        help="CLAHE contrast clip limit on CIE-LAB L channel (default: 2.0).",
    )
    parser.add_argument(
        "--detection-model",
        choices=["hog", "cnn"],
        default="hog",
        help="Face detector backend (default: hog).",
    )
    parser.add_argument(
        "--no-liveness",
        action="store_true",
        help="Disable EAR blink anti-spoofing check during --recognize.",
    )
    parser.add_argument(
        "--ear-threshold",
        type=float,
        default=0.21,
        help="Eye Aspect Ratio threshold for blink closure (default: 0.21).",
    )
    parser.add_argument(
        "--required-blinks",
        type=int,
        default=1,
        help="Number of complete blinks required to mark LIVE (default: 1).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional frame cap for --recognize (useful for scripted camera tests).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable OpenCV GUI window during --recognize.",
    )
    parser.add_argument(
        "--save-annotated",
        type=Path,
        default=None,
        help="Optional output image path when running --verify-image.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute the requested CLI workflow."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.add_student:
        student_id, name = args.add_student
        roster = load_students_roster(STUDENTS_JSON_PATH)
        roster[str(student_id).strip()] = {
            "name": name.strip(),
            "course": args.course.strip(),
        }
        save_students_roster(roster, STUDENTS_JSON_PATH)
        print(f"Registered student {student_id}: {name} ({args.course}) in {STUDENTS_JSON_PATH}")
        return 0

    if args.encode:
        encoder = FaceEncoder(
            clip_limit=args.clip_limit,
            detection_model=args.detection_model,
        )
        report = encoder.encode_directory(
            raw_dir=RAW_STUDENTS_DIR,
            students_json_path=STUDENTS_JSON_PATH,
            encodings_pkl_path=ENCODINGS_PKL_PATH,
            auto_register_missing=args.auto_register,
            default_course=args.course,
        )
        print(f"Scanned images      : {report.total_images}")
        print(f"Encoded faces       : {report.encoded_count}")
        print(f"Students encoded    : {report.encoded_student_ids}")
        print(f"Encodings database  : {report.encodings_path}")
        if report.failed_files:
            print("Failed files:")
            for fail in report.failed_files:
                print(f"  - {fail['file']}: {fail['reason']}")
        return 0

    if args.status:
        roster = load_students_roster(STUDENTS_JSON_PATH)
        db = load_encodings_database(ENCODINGS_PKL_PATH)
        recognizer = AttendanceRecognizer(distance_threshold=args.threshold)
        df_today = recognizer.load_daily_attendance(date.today())
        print(f"Roster students     : {len(roster)}")
        print(f"Enrolled embeddings : {len(db.get('records', []))}")
        print(f"Today's log file    : {recognizer.get_log_path(date.today())}")
        if not df_today.empty:
            print("\n" + df_today.to_string(index=False))
        return 0

    if args.verify_image:
        img_path: Path = args.verify_image
        if not img_path.exists():
            print(f"Error: Image not found: {img_path}", file=sys.stderr)
            return 1
        frame = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if frame is None:
            print(f"Error: OpenCV failed to decode image: {img_path}", file=sys.stderr)
            return 1
        recognizer = AttendanceRecognizer(
            distance_threshold=args.threshold,
            detection_model=args.detection_model,
            clahe_clip_limit=args.clip_limit,
        )
        result = recognizer.process_frame(
            frame,
            apply_clahe=True,
            liveness_detector=None,
            require_liveness=False,
            detection_scale=1.0,
            mark_attendance=True,
        )
        print(f"Faces detected: {len(result.detections)}")
        for det in result.detections:
            dist_str = f"{det.distance:.4f}" if det.distance is not None else "N/A"
            print(
                f"  - Status={det.status.value} | ID={det.student_id or '-'} | "
                f"Name={det.name} | Distance={dist_str} | Confidence={det.confidence:.1f}%"
            )
        if args.save_annotated:
            args.save_annotated.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.save_annotated), result.annotated_bgr)
            print(f"Annotated image saved to: {args.save_annotated}")
        return 0

    if args.recognize:
        recognizer = AttendanceRecognizer(
            distance_threshold=args.threshold,
            detection_model=args.detection_model,
            clahe_clip_limit=args.clip_limit,
        )
        if recognizer.known_encodings.shape[0] == 0:
            print(
                "Warning: data/encodings.pkl has 0 enrolled embeddings. "
                "Detected faces will be classified as NOT REGISTERED."
            )
        try:
            marked = recognizer.run_v4l2_attendance_loop(
                camera_index=args.camera_index,
                require_liveness=not args.no_liveness,
                required_blinks=args.required_blinks,
                ear_threshold=args.ear_threshold,
                max_frames=args.max_frames,
                show_window=not args.headless,
            )
        except RuntimeError as exc:
            print(f"Camera Error: {exc}", file=sys.stderr)
            return 1
        print(f"Session complete. Newly marked PRESENT: {marked}")
        print(f"Daily CSV log: {recognizer.get_log_path(date.today())}")
        return 0

    if args.evaluate:
        evaluator = BiometricEvaluator(
            encodings_pkl_path=ENCODINGS_PKL_PATH,
            test_dataset_dir=TEST_DATASET_DIR,
            evaluation_dir=EVALUATION_DIR,
            detection_model=args.detection_model,
            clahe_clip_limit=args.clip_limit,
        )
        try:
            report = evaluator.evaluate(threshold=args.threshold)
        except ValueError as exc:
            print(f"Evaluation Error: {exc}", file=sys.stderr)
            return 1

        print(f"Evaluated Samples        : {report.evaluated_samples}/{report.total_images}")
        print(f"Genuine / Impostor       : {report.genuine_count} / {report.impostor_count}")
        print(f"Threshold                : {report.threshold:.3f}")
        print(f"Verification Accuracy    : {report.accuracy * 100.0:.2f}%")
        print(f"Identification Accuracy  : {report.identification_accuracy * 100.0:.2f}%")
        print(f"FAR                      : {report.far * 100.0:.2f}%")
        print(f"FRR                      : {report.frr * 100.0:.2f}%")
        if report.eer is not None and report.eer_threshold is not None:
            print(f"EER                      : {report.eer * 100.0:.2f}% @ threshold {report.eer_threshold:.3f}")
        print(f"FAR/FRR/EER Plot         : {report.far_frr_curve_path}")
        print(f"Confusion Matrix Plot    : {report.confusion_matrix_path}")
        print(f"Details CSV              : {report.details_csv_path}")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
