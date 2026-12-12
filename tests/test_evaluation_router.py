import pytest
from unittest.mock import patch, Mock
from llm_evaluator.evaluation.evaluation_router import evaluate_test_case
from llm_evaluator.dataset.models import GoldenTestCase
from llm_evaluator.evaluation.evaluation_models import EvaluationResult
from llm_evaluator.evaluation.judge_models import JudgeResult


deterministic_data = GoldenTestCase(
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
)

llm_judge_data = GoldenTestCase(
    id="ATT_002",
    category="factual",
    question="What are queries in attention?",
    expected_answer="Queries represent the information being sought.",
    evaluation_type="llm_judge",
    source_url="https://d2l.ai/",
    validation_rule=None
)


def test_router_deterministic():
    actual = "3"
    mock_judge = Mock()

    expected_result = EvaluationResult(
        test_id=deterministic_data.id,
        evaluation_type=deterministic_data.evaluation_type,
        passed=True,
        reason=None
    )

    with patch(
        "llm_evaluator.evaluation.evaluation_router.evaluate_deterministic"
    ) as mock_evaluator:

        mock_evaluator.return_value = True

        result = evaluate_test_case(
            deterministic_data, actual, mock_judge
        )

        assert isinstance(result, EvaluationResult)
        assert result == expected_result

        mock_evaluator.assert_called_once_with(
            deterministic_data.expected_answer,
            actual,
            deterministic_data.validation_rule
        )

        mock_judge.assert_not_called()


def test_router_llm_judge():
    actual = (
        "Queries (Q) in attention mechanisms are learned vectors "
        "that represent what a token is 'looking for' from other "
        "tokens in a sequence"
    )

    expected_result = EvaluationResult(
        test_id=llm_judge_data.id,
        evaluation_type=llm_judge_data.evaluation_type,
        passed=True,
        reason="The generated answer is semantically equivalent."
    )

    mock_judge = Mock(
        return_value=JudgeResult(
            passed=True,
            reason="The generated answer is semantically equivalent."
        )
    )

    result = evaluate_test_case(
        llm_judge_data, actual, mock_judge
    )

    assert isinstance(result, EvaluationResult)
    assert result == expected_result

    mock_judge.assert_called_once_with(
        llm_judge_data,
        actual
    )


def test_router_deterministic_fails():
    actual = "5"
    mock_judge = Mock()

    expected_result = EvaluationResult(
        test_id=deterministic_data.id,
        evaluation_type=deterministic_data.evaluation_type,
        passed=False,
        reason=None
    )

    with patch(
        "llm_evaluator.evaluation.evaluation_router.evaluate_deterministic"
    ) as mock_evaluator:

        mock_evaluator.return_value = False

        result = evaluate_test_case(
            deterministic_data, actual, mock_judge
        )

        assert isinstance(result, EvaluationResult)
        assert result == expected_result

        mock_evaluator.assert_called_once_with(
            deterministic_data.expected_answer,
            actual,
            deterministic_data.validation_rule
        )

        mock_judge.assert_not_called()


def test_router_llm_judge_fails():
    actual = "Queries are used to store attention weights."

    expected_result = EvaluationResult(
        test_id=llm_judge_data.id,
        evaluation_type=llm_judge_data.evaluation_type,
        passed=False,
        reason="The generated answer incorrectly describes queries."
    )

    mock_judge = Mock(
        return_value=JudgeResult(
            passed=False,
            reason="The generated answer incorrectly describes queries."
        )
    )

    result = evaluate_test_case(
        llm_judge_data, actual, mock_judge
    )

    assert isinstance(result, EvaluationResult)
    assert result == expected_result

    mock_judge.assert_called_once_with(
        llm_judge_data,
        actual
    )


def test_router_llm_judge_exception():
    actual = (
        "Queries (Q) in attention mechanisms are learned vectors "
        "that represent what a token is 'looking for' from other "
        "tokens in a sequence"
    )

    mock_judge = Mock(
        side_effect=RuntimeError("Claude API unavailable")
    )

    with pytest.raises(RuntimeError, match="Claude API unavailable"):
        evaluate_test_case(
            llm_judge_data, actual, mock_judge
        )

    mock_judge.assert_called_once_with(
        llm_judge_data,
        actual
    )