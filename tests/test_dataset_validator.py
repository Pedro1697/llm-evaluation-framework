import pytest
from llm_evaluator.dataset.dataset_validator import validate_dataset
from llm_evaluator.dataset.models import GoldenTestCase
from pydantic import ValidationError
cases_to_validate = [
  {
    "id": "ATT_001",
    "category": "factual",
    "question": "What are the roles of queries, keys, and values in attention?",
    "expected_answer": "Queries specify what to retrieve, keys are compared with queries to compute attention weights, and values are aggregated using those weights.",
    "evaluation_type": "llm_judge",
    "source_url": "https://d2l.ai/chapter_attention-mechanisms-and-transformers/queries-keys-values.html"
  },
  {
    "id": "ATT_002",
    "category": "factual",
    "question": "What is an attention weight?",
    "expected_answer": "An attention weight represents the relative importance assigned to a value for a given query, typically obtained by normalizing compatibility scores.",
    "evaluation_type": "llm_judge",
    "source_url": "https://d2l.ai/chapter_attention-mechanisms-and-transformers/attention-pooling.html"
  }
]

duplicated_cases = [
  {
    "id": "ATT_001",
    "category": "factual",
    "question": "What are the roles of queries, keys, and values in attention?",
    "expected_answer": "Queries specify what to retrieve, keys are compared with queries to compute attention weights, and values are aggregated using those weights.",
    "evaluation_type": "llm_judge",
    "source_url": "https://d2l.ai/chapter_attention-mechanisms-and-transformers/queries-keys-values.html"
  },
    {
    "id": "ATT_001",
    "category": "factual",
    "question": "What are the roles of queries, keys, and values in attention?",
    "expected_answer": "Queries specify what to retrieve, keys are compared with queries to compute attention weights, and values are aggregated using those weights.",
    "evaluation_type": "llm_judge",
    "source_url": "https://d2l.ai/chapter_attention-mechanisms-and-transformers/queries-keys-values.html"
  }
  
]

llm_test_data_not_valid = {
    "id": "ATT_001",
    "category": "factual",
    "question": "What are the roles of queries, keys, and values in attention?",
    "expected_answer": {"answer":"Queries specify what to retrieve, keys are compared with queries to compute attention weights, and values are aggregated using those weights."},
    "evaluation_type": "llm_judge",
    "source_url": "https://d2l.ai/chapter_attention-mechanisms-and-transformers/queries-keys-values.html"
  }

def test_empty_dataset():
    with pytest.raises(ValueError,match="Golden dataset is empty"):
        validate_dataset([])

def test_duplicate_ids():
    with pytest.raises(ValueError,match="duplicated"):
        validate_dataset(duplicated_cases) 

def test_valid_dataset():
    valid_dataset = validate_dataset(cases_to_validate)
    assert len(valid_dataset) == 2
    assert all(isinstance(case,GoldenTestCase) for case in valid_dataset)

@pytest.mark.parametrize(
    "rule",
    [
        "numeric_equal",
        "exact_match",
        "json_exact",
        "two_sentences_and_phrase:token order"
    ]
)
def test_valid_rules(rule):
    test_data = cases_to_validate[0].copy()

    test_data["evaluation_type"] = "deterministic"
    test_data["validation_rule"] = rule

    result = GoldenTestCase.model_validate(test_data)

    assert result.validation_rule == rule


@pytest.mark.parametrize(
    "rule",
    [
        "unknown_rule",
        "two_sentences_and_phrase:",
        "two_sentences_and_phrase:   ",
        None
    ]
)
def test_not_valid_rules(rule):
    test_data = cases_to_validate[0].copy()
    test_data["evaluation_type"] = "deterministic"
    test_data["validation_rule"] = rule

    with pytest.raises(ValueError):
        GoldenTestCase.model_validate(test_data)

def test_llm_judge_not_valid_data():
    with pytest.raises(ValidationError):
        GoldenTestCase.model_validate(test_llm_judge_not_valid_data)