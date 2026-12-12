import pytest
from unittest.mock import patch
from llm_evaluator.dataset.models import GoldenTestCase
from llm_evaluator.evaluation.judge_models import JudgeResult
from llm_evaluator.evaluation.llm_judge import create_judge


@pytest.fixture
def valid_test_case():
    return GoldenTestCase(
        id="ATT_001",
        category="factual",
        question="What are queries in attention?",
        expected_answer="Queries represent the information being sought.",
        evaluation_type="llm_judge",
        source_url="https://d2l.ai/",
        validation_rule=None
    )


@pytest.fixture
def mocked_judge():
    model_name = "test-judge-model"

    with patch("llm_evaluator.evaluation.llm_judge.ChatAnthropic") as mock_chat, \
         patch("llm_evaluator.evaluation.llm_judge.ChatPromptTemplate") as mock_prompt:

        mock_llm = mock_chat.return_value

        mock_structured_model = (
            mock_llm.with_structured_output.return_value
        )

        mock_template = mock_prompt.from_messages.return_value
        mock_chain = mock_template.__or__.return_value

        judge = create_judge(model_name)

        mock_chat.assert_called_once_with(model_name=model_name)

        mock_llm.with_structured_output.assert_called_once_with(
            JudgeResult
        )

        mock_template.__or__.assert_called_once_with(
            mock_structured_model
        )

        yield judge, mock_chain


def test_llm_judge_passes(valid_test_case, mocked_judge):
    judge, mock_chain = mocked_judge

    expected_result = JudgeResult(
        passed=True,
        reason="The generated answer is semantically equivalent."
    )

    mock_chain.invoke.return_value = expected_result

    actual = "Queries describe what information we want to retrieve."

    result = judge(valid_test_case, actual)

    assert isinstance(result, JudgeResult)
    assert result.passed is True
    assert result.reason == expected_result.reason

    mock_chain.invoke.assert_called_once_with({
        "question": valid_test_case.question,
        "expected": valid_test_case.expected_answer,
        "actual": actual
    })


def test_llm_judge_fails(valid_test_case, mocked_judge):
    judge, mock_chain = mocked_judge

    expected_result = JudgeResult(
        passed=False,
        reason="The generated answer does not match the reference answer"
    )

    mock_chain.invoke.return_value = expected_result

    actual = "The pizza is good"

    result = judge(valid_test_case, actual)

    assert isinstance(result, JudgeResult)
    assert result.passed is False
    assert result.reason == expected_result.reason

    mock_chain.invoke.assert_called_once_with({
        "question": valid_test_case.question,
        "expected": valid_test_case.expected_answer,
        "actual": actual
    })


def test_llm_judge_api_failure(valid_test_case, mocked_judge):
    judge, mock_chain = mocked_judge

    actual = "Generated Answer"

    mock_chain.invoke.side_effect = RuntimeError(
        "Claude API run timeout"
    )

    with pytest.raises(RuntimeError, match="Claude API run timeout"):
        judge(valid_test_case, actual)

    mock_chain.invoke.assert_called_once_with({
        "question": valid_test_case.question,
        "expected": valid_test_case.expected_answer,
        "actual": actual
    })