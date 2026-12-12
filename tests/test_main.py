import pytest
from pathlib import Path
from unittest.mock import patch
from llm_evaluator.main import parse_arguments, main
from llm_evaluator.config import EvaluationConfig
from llm_evaluator.main import run_evaluation
from llm_evaluator.config import QualityGateConfig
from llm_evaluator.regression.quality_gate_models import QualityGateResult
from llm_evaluator.main import run_comparison

def test_parse_evaluate_command():
    with patch("sys.argv", ["llm-evaluator", "evaluate"]):
        args = parse_arguments()
        assert args.command == "evaluate"


def test_parse_compare_command():
    with patch("sys.argv", ["llm-evaluator",
                            "compare",
                             "--baseline", 
                             "runs/baseline.json",
                             "--candidate",
                            "runs/candidate.json"]):
            args = parse_arguments()
            assert args.command == "compare"
            assert args.baseline == Path("runs/baseline.json")
            assert args.candidate == Path("runs/candidate.json")
            config = QualityGateConfig()

            assert args.min_pass_rate == config.min_pass_rate
            assert args.max_pass_rate_drop == config.max_pass_rate_drop
            assert args.max_regressions == config.max_regressions

def test_parse_compare_missing_arguments():
    with patch("sys.argv", [
        "llm-evaluator",
        "compare",
        "--baseline",
        "runs/baseline.json"
    ]):
        with pytest.raises(SystemExit) as exc_info:
            parse_arguments()

        assert exc_info.value.code == 2

def test_main_evaluate_command():
     with patch("sys.argv", ["llm-evaluator", "evaluate"]), \
     patch("llm_evaluator.main.run_evaluation") as mock_evaluation:
          main()
          mock_evaluation.assert_called_once_with()

def test_main_compare_command():
    with patch("sys.argv", [
        "llm-evaluator",
        "compare",
        "--baseline",
        "runs/baseline.json",
        "--candidate",
        "runs/candidate.json"
    ]), patch(
        "llm_evaluator.main.run_comparison",
        return_value=QualityGateResult(
            passed=True,
            violations=[]
        )
    ) as mock_comparison:

        main()

        mock_comparison.assert_called_once_with(
            baseline_path=Path("runs/baseline.json"),
            candidate_path=Path("runs/candidate.json"),
            config=QualityGateConfig()
            )

def test_main_execution_error(capsys):
    with patch("sys.argv", ["llm-evaluator", "evaluate"]), \
         patch(
             "llm_evaluator.main.run_evaluation",
             side_effect=ValueError("Invalid evaluation data")
         ):

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 1

    captured = capsys.readouterr()

    assert "Error: Invalid evaluation data" in captured.err
    assert captured.out == ""

def test_run_evaluation_config_propagation():
    config = EvaluationConfig(
        model_name="test-generator",
        judge_model_name="test-judge",
        prompt_version="v3",
        dataset_version="v2"
    )

    with patch("llm_evaluator.main.EvaluationConfig",
               return_value=config), \
         patch("llm_evaluator.main.load_dataset"), \
         patch("llm_evaluator.main.validate_dataset") as mock_validate, \
         patch("llm_evaluator.main.create_generator") as mock_generator, \
         patch("llm_evaluator.main.generate_responses") as mock_generate, \
         patch("llm_evaluator.main.create_judge") as mock_judge, \
         patch("llm_evaluator.main.evaluate_dataset") as mock_evaluate, \
         patch("llm_evaluator.main.calculate_metrics") as mock_metrics, \
         patch("llm_evaluator.main.EvaluationRun") as mock_run, \
         patch("llm_evaluator.main.save_run") as mock_save, \
         patch("llm_evaluator.main.get_current_run_tree",
               return_value=None):

        mock_metrics.return_value.pass_rate = 1.0

        run_evaluation()

        mock_generator.assert_called_once_with(
            config.model_name
        )

        mock_judge.assert_called_once_with(
            config.judge_model_name
        )

        mock_generate.assert_called_once_with(
            test_cases=mock_validate.return_value,
            generator=mock_generator.return_value
        )

        mock_evaluate.assert_called_once_with(
            test_cases=mock_validate.return_value,
            actual_answers=mock_generate.return_value,
            judge=mock_judge.return_value
        )

        run_kwargs = mock_run.call_args.kwargs

        assert run_kwargs["model_name"] == config.model_name
        assert run_kwargs["judge_model_name"] == config.judge_model_name
        assert run_kwargs["prompt_version"] == config.prompt_version
        assert run_kwargs["dataset_version"] == config.dataset_version

        mock_save.assert_called_once()
        assert mock_save.call_args.kwargs["run"] is mock_run.return_value

@pytest.mark.parametrize(
    "violations",
    [
        ["Minimum pass rate not met"],
        ["Maximum regressions exceeded"],
        [
            "Minimum pass rate not met",
            "Maximum regressions exceeded"
        ]
    ]
)
def test_main_quality_gate_failed(violations):
    with patch("sys.argv", [
        "llm-evaluator",
        "compare",
        "--baseline",
        "runs/baseline.json",
        "--candidate",
        "runs/candidate.json"
    ]), patch(
        "llm_evaluator.main.run_comparison",
        return_value=QualityGateResult(
            passed=False,
            violations=violations
        )
    ):

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 3

@pytest.mark.parametrize(
    "error",
    [
        OSError("Unable to load evaluation run"),
        ValueError("Incompatible evaluation runs")
    ]
)
def test_main_comparison_execution_error(error, capsys):
    with patch("sys.argv", [
        "llm-evaluator",
        "compare",
        "--baseline",
        "runs/baseline.json",
        "--candidate",
        "runs/candidate.json"
    ]), patch(
        "llm_evaluator.main.run_comparison",
        side_effect=error
    ):

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 1

    captured = capsys.readouterr()

    assert f"Error: {error}" in captured.err
    assert captured.out == ""

@pytest.mark.parametrize(
    "passed, violations",
    [
        (True, []),
        (False, ["Maximum regressions exceeded"]),
        (
            False,
            [
                "Minimum pass rate not met",
                "Maximum regressions exceeded"
            ]
        )
    ]
)
def test_run_comparison_quality_gate(
    passed,
    violations,
    capsys
):
    baseline_path = Path("runs/baseline.json")
    candidate_path = Path("runs/candidate.json")

    config = QualityGateConfig()

    quality_gate_result = QualityGateResult(
        passed=passed,
        violations=violations
    )

    with patch(
        "llm_evaluator.main.load_run"
    ) as mock_load, \
         patch(
             "llm_evaluator.main.compare_runs"
         ) as mock_compare, \
         patch(
             "llm_evaluator.main.format_comparison_report",
             return_value="Comparison report"
         ) as mock_report, \
         patch(
             "llm_evaluator.main.evaluate_quality_gate",
             return_value=quality_gate_result
         ) as mock_gate:

        result = run_comparison(
            baseline_path=baseline_path,
            candidate_path=candidate_path,
            config=config
            )

        assert mock_load.call_count == 2

        assert mock_load.call_args_list[0].args == (
            baseline_path,
        )

        assert mock_load.call_args_list[1].args == (
            candidate_path,
        )

        mock_compare.assert_called_once_with(
            baseline=mock_load.return_value,
            candidate=mock_load.return_value
        )

        mock_report.assert_called_once_with(
            comparison=mock_compare.return_value
        )


        mock_gate.assert_called_once_with(
            comparison=mock_compare.return_value,
            config=config
        )

        assert result is quality_gate_result

    captured = capsys.readouterr()

    assert "Comparison report" in captured.out
    assert "Quality Gate" in captured.out

    if passed:
        assert "Status: PASSED" in captured.out
        assert "Violations:" not in captured.out
    else:
        assert "Status: FAILED" in captured.out
        assert "Violations:" in captured.out

        for violation in violations:
            assert f"- {violation}" in captured.out

    assert captured.err == ""

def test_parse_custom_quality_gate_arguments():
    with patch("sys.argv", [
        "llm-evaluator",
        "compare",
        "--baseline",
        "runs/baseline.json",
        "--candidate",
        "runs/candidate.json",
        "--min-pass-rate",
        "0.90",
        "--max-pass-rate-drop",
        "0.02",
        "--max-regressions",
        "2"
    ]):
        args = parse_arguments()

        assert args.min_pass_rate == 0.90
        assert args.max_pass_rate_drop == 0.02
        assert args.max_regressions == 2

@pytest.mark.parametrize(
    "argument, value",
    [
        ("--min-pass-rate", "abc"),
        ("--max-pass-rate-drop", "abc"),
        ("--max-regressions", "abc"),
        ("--max-regressions", "1.5")
    ]
)
def test_parse_invalid_quality_gate_argument_types(
    argument,
    value
):
    with patch("sys.argv", [
        "llm-evaluator",
        "compare",
        "--baseline",
        "runs/baseline.json",
        "--candidate",
        "runs/candidate.json",
        argument,
        value
    ]):
        with pytest.raises(SystemExit) as exc_info:
            parse_arguments()

        assert exc_info.value.code == 2


def test_main_custom_quality_gate_config():
    expected_config = QualityGateConfig(
        min_pass_rate=0.90,
        max_pass_rate_drop=0.02,
        max_regressions=2
    )

    with patch("sys.argv", [
        "llm-evaluator",
        "compare",
        "--baseline",
        "runs/baseline.json",
        "--candidate",
        "runs/candidate.json",
        "--min-pass-rate",
        "0.90",
        "--max-pass-rate-drop",
        "0.02",
        "--max-regressions",
        "2"
    ]), patch(
        "llm_evaluator.main.run_comparison",
        return_value=QualityGateResult(
            passed=True,
            violations=[]
        )
    ) as mock_comparison:

        main()

        mock_comparison.assert_called_once_with(
            baseline_path=Path("runs/baseline.json"),
            candidate_path=Path("runs/candidate.json"),
            config=expected_config
        )

@pytest.mark.parametrize(
    "argument, value, field",
    [
        ("--min-pass-rate", "-0.1", "min_pass_rate"),
        ("--min-pass-rate", "1.1", "min_pass_rate"),
        ("--max-pass-rate-drop", "-0.1", "max_pass_rate_drop"),
        ("--max-pass-rate-drop", "1.1", "max_pass_rate_drop"),
        ("--max-regressions", "-1", "max_regressions")
    ]
)
def test_main_invalid_quality_gate_config(
    argument,
    value,
    field,
    capsys
):
    with patch("sys.argv", [
        "llm-evaluator",
        "compare",
        "--baseline",
        "runs/baseline.json",
        "--candidate",
        "runs/candidate.json",
        argument,
        value
    ]), patch(
        "llm_evaluator.main.run_comparison"
    ) as mock_comparison:

        with pytest.raises(SystemExit) as exc_info:
            main()

        assert exc_info.value.code == 1

        mock_comparison.assert_not_called()

    captured = capsys.readouterr()

    assert "Error:" in captured.err
    assert field in captured.err
    assert captured.out == ""