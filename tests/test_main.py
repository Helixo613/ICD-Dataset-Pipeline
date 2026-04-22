from main import build_parser


def test_build_parser_supports_core_commands():
    parser = build_parser()
    for command in (
        "download",
        "build",
        "audit",
        "train-v1-baselines",
        "check-sources",
        "predict-v1",
        "build-v2",
        "audit-v2",
        "prepare-v2-reranker",
        "train-v2-reranker",
        "predict-v2",
    ):
        args = parser.parse_args([command])
        assert args.command == command


def test_predict_v2_parser_accepts_input_fields():
    parser = build_parser()
    args = parser.parse_args(
        [
            "predict-v2",
            "--medication",
            "metformin",
            "--complaint",
            "type 2 diabetes mellitus",
            "--duration-days",
            "30",
            "--top-k",
            "3",
        ]
    )
    assert args.medication == "metformin"
    assert args.top_k == 3


def test_predict_from_ocr_json_parser_accepts_input_file():
    parser = build_parser()
    args = parser.parse_args(["predict-from-ocr-json", "--input", "demo/ocr_samples/diabetes.json", "--top-k", "3"])
    assert args.input.endswith("diabetes.json")
    assert args.top_k == 3
