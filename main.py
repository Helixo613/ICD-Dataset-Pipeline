from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.pipeline import audit_v2_dataset, build_dataset_from_disk, build_v2_dataset, download_raw_sources
from src.quality_checks import summarize_dataset, summarize_source_readiness
from src.baselines.run_all import run_all_v1_baselines
from src.v1.infer import predict_with_tfidf_model
from src.v2.candidates import build_reranker_artifacts
from src.v2.contracts import validate_dataset_contract, validate_model_contract
from src.v2.demo import predict_from_ocr_json
from src.v2.infer import predict_v2_for_frame
from src.v2.train_reranker import train_v2_reranker_from_artifacts

import pandas as pd
from src.config import PROCESSED_DIR, RAW_DIR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ICD dataset pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("download")
    subparsers.add_parser("build")
    subparsers.add_parser("audit")
    subparsers.add_parser("train-v1-baselines")
    subparsers.add_parser("check-sources")
    subparsers.add_parser("predict-v1")
    build_v2 = subparsers.add_parser("build-v2")
    build_v2.add_argument("--strong-only", action="store_true")
    build_v2.add_argument("--sources", default="")
    build_v2.add_argument("--local-weak-only", action="store_true")
    subparsers.add_parser("audit-v2")
    subparsers.add_parser("prepare-v2-reranker")
    subparsers.add_parser("train-v2-reranker")
    predict_v2 = subparsers.add_parser("predict-v2")
    predict_v2.add_argument("--medication", required=False, default="metformin")
    predict_v2.add_argument("--complaint", required=False, default="type 2 diabetes mellitus")
    predict_v2.add_argument("--duration-days", type=int, required=False, default=30)
    predict_v2.add_argument("--top-k", type=int, required=False, default=5)
    predict_ocr = subparsers.add_parser("predict-from-ocr-json")
    predict_ocr.add_argument("--input", required=True)
    predict_ocr.add_argument("--top-k", type=int, required=False, default=5)
    return parser


def run_download() -> list[dict[str, str]]:
    return [{"path": str(path)} for path in download_raw_sources()]


def run_build() -> dict[str, object]:
    return build_dataset_from_disk()


def run_audit() -> dict[str, int]:
    frame = pd.read_parquet(PROCESSED_DIR / "unified_icd_dataset.parquet")
    return summarize_dataset(frame)


def run_train_v1_baselines() -> dict[str, object]:
    return run_all_v1_baselines(Path("data/sample_processed"), Path("artifacts/v1_baselines"))


def run_check_sources() -> dict[str, dict[str, object]]:
    return summarize_source_readiness(RAW_DIR)


def run_predict_v1() -> dict[str, str]:
    sample = pd.DataFrame(
        [
            {
                "medication_text": "metformin",
                "chief_complaint_text": "type 2 diabetes mellitus",
                "duration_days": 30,
            }
        ]
    )
    predictions = predict_with_tfidf_model(Path("artifacts/v1_baselines/tfidf/model.joblib"), sample)
    return {"pred_label": str(predictions.iloc[0]["pred_label"])}


def run_build_v2(
    strong_only: bool = False,
    sources: str = "",
    local_weak_only: bool = False,
) -> dict[str, object]:
    selected = tuple(filter(None, [value.strip() for value in sources.split(",")])) or None
    result = build_v2_dataset(
        strong_only=strong_only,
        sources=selected,
        local_weak_only=local_weak_only,
    )
    validate_dataset_contract(PROCESSED_DIR)
    return result


def run_audit_v2() -> dict[str, object]:
    report = audit_v2_dataset(PROCESSED_DIR)
    report_path = Path("docs/V2_DATASET_REPORT.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        "# V2 Dataset Report\n\n```json\n" + json.dumps(report, indent=2) + "\n```\n",
        encoding="utf-8",
    )
    return report


def run_prepare_v2_reranker() -> dict[str, object]:
    return build_reranker_artifacts(PROCESSED_DIR, Path("artifacts/v2_reranker"))


def run_train_v2_reranker() -> dict[str, object]:
    result = train_v2_reranker_from_artifacts(
        Path("artifacts/v2_reranker"),
        Path("artifacts/v2_reranker_model"),
    )
    validate_model_contract(Path("."))
    return result


def run_predict_v2(
    medication: str = "metformin",
    complaint: str = "type 2 diabetes mellitus",
    duration_days: int | None = 30,
    top_k: int = 5,
) -> list[dict[str, object]]:
    from src.v2.infer import predict_v2

    predictions = predict_v2(
        medication_text=medication,
        chief_complaint_text=complaint,
        duration_days=duration_days,
        processed_dir=PROCESSED_DIR,
        model_path=Path("artifacts/v2_reranker_model/model.joblib"),
        max_candidates=max(top_k, 5),
        top_k=top_k,
    )
    return predictions.to_dict(orient="records")


def run_predict_from_ocr_json(input_path: str, top_k: int = 5) -> dict[str, object]:
    return predict_from_ocr_json(
        Path(input_path),
        processed_dir=PROCESSED_DIR,
        model_path=Path("artifacts/v2_reranker_model/model.joblib"),
        top_k=top_k,
    )


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "download":
        run_download()
    elif args.command == "build":
        run_build()
    elif args.command == "audit":
        run_audit()
    elif args.command == "train-v1-baselines":
        run_train_v1_baselines()
    elif args.command == "check-sources":
        run_check_sources()
    elif args.command == "predict-v1":
        run_predict_v1()
    elif args.command == "build-v2":
        run_build_v2(
            strong_only=args.strong_only,
            sources=args.sources,
            local_weak_only=args.local_weak_only,
        )
    elif args.command == "audit-v2":
        run_audit_v2()
    elif args.command == "prepare-v2-reranker":
        run_prepare_v2_reranker()
    elif args.command == "train-v2-reranker":
        run_train_v2_reranker()
    elif args.command == "predict-v2":
        run_predict_v2(
            medication=args.medication,
            complaint=args.complaint,
            duration_days=args.duration_days,
            top_k=args.top_k,
        )
    elif args.command == "predict-from-ocr-json":
        run_predict_from_ocr_json(args.input, top_k=args.top_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
