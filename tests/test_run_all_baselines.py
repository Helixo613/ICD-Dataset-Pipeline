from main import build_parser


def test_build_parser_supports_train_v1_baselines():
    parser = build_parser()
    args = parser.parse_args(["train-v1-baselines"])
    assert args.command == "train-v1-baselines"
