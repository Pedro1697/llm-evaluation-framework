import pytest
from unittest.mock import patch, call, Mock
from llm_evaluator.evaluation.evaluation_runner import evaluate_dataset
from llm_evaluator.dataset.models import GoldenTestCase
from llm_evaluator.evaluation.evaluation_models import EvaluationResult


dataset = [
    GoldenTestCase(
        id="ATT_011",
        category="mathematical",
        question=(
            "In scaled dot-product attention, the query-key dot product "
            "is 18 and the key dimension is 36. What is the scaled score "
            "before softmax? Return only the number."
        ),
        expected_answer="3",
        evaluation_type="deterministic",
        source_url="https://d2l.ai/chapter_attention-mechanisms-and-transformers/attention-scoring-functions.html",
        validation_rule="numeric_equal"
    ),
    GoldenTestCase(
        id="ATT_002",
        category="factual",
        question="What are queries in attention?",
        expected_answer="Queries represent the information being sought.",
        evaluation_type="llm_judge",
        source_url="https://d2l.ai/",
        validation_rule=None
    )
]

actual_answers = {
    "ATT_011": "3",
    "ATT_002": "Queries represent the information being sought."
}

incomplete_answers = {
    "ATT_011": "3"
}

deterministic_result = EvaluationResult(
    test_id=dataset[0].id,
    evaluation_type="deterministic",
    passed=True,
    reason=None
)

llm_judge_result = EvaluationResult(
    test_id=dataset[1].id,
    evaluation_type="llm_judge",
    passed=True,
    reason="The generated answer is semantically equivalent."
)


def test_evaluate_dataset_success():
    mock_judge = Mock()

    expected_result: list[EvaluationResult] = [
        deterministic_result,
        llm_judge_result
    ]

    with patch(
        "llm_evaluator.evaluation.evaluation_runner.evaluate_test_case"
    ) as mock_evaluator:

        mock_evaluator.side_effect = expected_result

        result = evaluate_dataset(
            dataset,
            actual_answers=actual_answers,
            judge=mock_judge
        )

        assert len(result) == 2
        assert isinstance(result, list)
        assert result == expected_result

        mock_evaluator.assert_has_calls([
            call(dataset[0], actual_answers["ATT_011"], mock_judge),
            call(dataset[1], actual_answers["ATT_002"], mock_judge)
        ])

        assert mock_evaluator.call_count == 2


def test_evaluate_missing_answers():
    mock_judge = Mock()

    with patch(
        "llm_evaluator.evaluation.evaluation_runner.evaluate_test_case"
    ) as mock_evaluator:

        with pytest.raises(ValueError, match="ATT_002"):
            evaluate_dataset(
                dataset,
                incomplete_answers,
                mock_judge
            )

        mock_evaluator.assert_not_called()
        mock_judge.assert_not_called()


def test_evaluate_dataset_exception():
    mock_judge = Mock()

    with patch(
        "llm_evaluator.evaluation.evaluation_runner.evaluate_test_case"
    ) as mock_evaluator:

        mock_evaluator.side_effect = RuntimeError(
            "Evaluation failed"
        )

        with pytest.raises(RuntimeError, match="Evaluation failed"):
            evaluate_dataset(
                dataset,
                actual_answers,
                mock_judge
            )

        mock_evaluator.assert_called_once_with(
            dataset[0],
            actual_answers[dataset[0].id],
            mock_judge
        )