import pytest
from unittest.mock import patch
from langchain_core.messages import AIMessage
from llm_evaluator.generation.target_llm import create_generator


def test_generate_answer_success():
    expected_answer = (
        "Attention mechanisms assign weights to relevant information."
    )
    question = "What is an attention mechanism?"
    model_name = "test-model"

    with patch("llm_evaluator.generation.target_llm.ChatAnthropic") as mock_chat:
        mock_llm = mock_chat.return_value

        mock_llm.invoke.return_value = AIMessage(
            content=expected_answer
        )

        generator = create_generator(model_name)
        answer = generator(question)

        assert isinstance(answer, str)
        assert answer == expected_answer

        mock_chat.assert_called_once_with(model_name=model_name)
        mock_llm.invoke.assert_called_once_with(question)


def test_generate_answer_api_failure():
    question = "What is an attention mechanism?"
    model_name = "test-model"

    with patch("llm_evaluator.generation.target_llm.ChatAnthropic") as mock_chat:
        mock_llm = mock_chat.return_value

        mock_llm.invoke.side_effect = RuntimeError("API timeout")

        generator = create_generator(model_name)

        with pytest.raises(RuntimeError, match="API timeout"):
            generator(question)

        mock_chat.assert_called_once_with(model_name=model_name)
        mock_llm.invoke.assert_called_once_with(question)