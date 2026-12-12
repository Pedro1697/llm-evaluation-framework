from .dataset.json_loader import load_dataset
from .config import EvaluationConfig, QualityGateConfig
from .dataset.dataset_validator import validate_dataset
from .generation.response_generator import generate_responses
from .generation.target_llm import create_generator
from .evaluation.evaluation_runner import evaluate_dataset
from .metrics.metrics_calculator import calculate_metrics
from .storage.run_models import EvaluationRun
from .storage.run_storage import save_run, load_run
from .regression.regression_engine import compare_runs
from .reporting.reporting import format_comparison_report
from datetime import datetime, timezone
from pathlib import Path
import argparse
import sys
from langsmith import traceable, get_current_run_tree
from .evaluation.llm_judge import create_judge
from .regression.quality_gate import evaluate_quality_gate
from .regression.quality_gate_models import QualityGateResult


@traceable(name="evaluation_run",run_type="chain")
def run_evaluation() -> None:
    config = EvaluationConfig()
    print("Hello from llm-evaluator!")

    project_root = Path(__file__).resolve().parents[2]
    dataset_path = project_root / "data" / "golden_dataset.json"

    dataset = load_dataset(dataset_path)
    validated_dataset = validate_dataset(dataset)
    generator = create_generator(config.model_name)
    actual_answers = generate_responses(test_cases=validated_dataset,generator=generator)
    judge = create_judge(config.judge_model_name)
    results = evaluate_dataset(test_cases=validated_dataset,actual_answers=actual_answers,judge=judge)
    metrics = calculate_metrics(results=results)
    tree = get_current_run_tree()
    langsmith_trace_id = (str(tree.trace_id) if tree is not None else None)
    run  = EvaluationRun(
        langsmith_trace_id=langsmith_trace_id,
        timestamp= datetime.now(timezone.utc),
        model_name= config.model_name,
        judge_model_name= config.judge_model_name,
        prompt_version= config.prompt_version,
        dataset_version= config.dataset_version,
        results=results,
        metrics= metrics
    )
    if tree is not None:
            tree.add_metadata({
                "run_id":run.run_id,
                "model_name":run.model_name,
                "judge_model_name":run.judge_model_name,
                "prompt_version":run.prompt_version,
                "dataset_version":run.dataset_version,
                "timestamp":run.timestamp.isoformat()
                    })
    
    output_dir = project_root/"runs"
    saved_path = save_run(run=run,output_dir=output_dir)

    print("\nEvaluation completed")
    print(f"Total cases: {metrics.total_cases}")
    print(f"Passed cases: {metrics.passed_cases}")
    print(f"Failed cases: {metrics.failed_cases}")
    print(f"Pass rate: {metrics.pass_rate:.2%}")
    print(f"evaluation run saved to: {saved_path}")

def parse_arguments() -> argparse.Namespace:

    quality_gate_config = QualityGateConfig()

    parser = argparse.ArgumentParser(
        prog="llm-evaluator",
        description="Main command to call the LLM evaluator"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    subparsers.add_parser(
        "evaluate",
        help="Execute the evaluation pipeline"
    )

    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare two evaluation runs"
    )

    compare_parser.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="Path to the baseline evaluation run"
    )

    compare_parser.add_argument(
        "--candidate",
        type=Path,
        required=True,
        help="Path to the candidate evaluation run"
    )

    compare_parser.add_argument(
        "--min-pass-rate",
        type=float,
        default=quality_gate_config.min_pass_rate,
        help="Minimum required candidate pass rate (0 to 1)"
    )

    compare_parser.add_argument(
        "--max-pass-rate-drop",
        type=float,
        default=quality_gate_config.max_pass_rate_drop,
        help="Maximum allowed absolute pass rate drop (0 to 1)"
    )

    compare_parser.add_argument(
        "--max-regressions",
        type=int,
        default=quality_gate_config.max_regressions,
        help="Maximum number of allowed regressions"
    )

    return parser.parse_args()

def run_comparison(baseline_path: Path, candidate_path: Path,config:QualityGateConfig) -> QualityGateResult:
    baseline = load_run(baseline_path)
    candidate = load_run(candidate_path)

    comparison = compare_runs(baseline=baseline,
                              candidate=candidate)
    print(format_comparison_report(comparison=comparison))


    quality_gate_result = evaluate_quality_gate(comparison=comparison,config=config)

    print("\nQuality Gate")
    print("------------")
    print(f"Status: {'PASSED' if quality_gate_result.passed else 'FAILED'}")

    if not quality_gate_result.passed:
        print("\nViolations:")
        for violation in quality_gate_result.violations:
            print(f"- {violation}")

    return quality_gate_result


def main() -> None:
    args = parse_arguments()
    try:
        if args.command == "evaluate":
            run_evaluation()
        elif args.command == "compare":
            config = QualityGateConfig(
                min_pass_rate=args.min_pass_rate,
                max_pass_rate_drop=args.max_pass_rate_drop,
                max_regressions=args.max_regressions
            )
            quality_gate_result = run_comparison(baseline_path=args.baseline,
                        candidate_path=args.candidate,config=config)
            if quality_gate_result.passed is False:
                sys.exit(3)
    except (OSError,ValueError) as error: 
        print(f"Error: {error}",file=sys.stderr)
        sys.exit(1)

if __name__ =="__main__":
    main()