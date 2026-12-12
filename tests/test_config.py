import pytest
from pydantic import ValidationError
from llm_evaluator.config import EvaluationConfig, QualityGateConfig


def test_default_config():
    config = EvaluationConfig()

    assert config.model_name == "claude-haiku-5-5"
    assert config.judge_model_name == "claude-haiku-5-5"
    assert config.prompt_version == "v1"
    assert config.dataset_version == "v1"


def test_custom_config():
    config = EvaluationConfig(
        model_name="custom-generator",
        judge_model_name="custom-judge",
        prompt_version="v3",
        dataset_version="v2"
    )

    assert config.model_name == "custom-generator"
    assert config.judge_model_name == "custom-judge"
    assert config.prompt_version == "v3"
    assert config.dataset_version == "v2"


@pytest.mark.parametrize(
    "field",
    [
        "model_name",
        "judge_model_name",
        "prompt_version",
        "dataset_version"
    ]
)
def test_empty_config_fields(field):
    with pytest.raises(ValidationError) as exc_info:
        EvaluationConfig(**{field: ""})

    assert exc_info.value.errors()[0]["loc"] == (field,)
    assert exc_info.value.errors()[0]["type"] == "string_too_short"

def test_default_quality_gate_config():
    config = QualityGateConfig()

    assert config.min_pass_rate == 0.80
    assert config.max_pass_rate_drop == 0.05
    assert config.max_regressions == 0


def test_custom_quality_gate_config():
    config = QualityGateConfig(
        min_pass_rate=0.90,
        max_pass_rate_drop=0.02,
        max_regressions=2
    )

    assert config.min_pass_rate == 0.90
    assert config.max_pass_rate_drop == 0.02
    assert config.max_regressions == 2


@pytest.mark.parametrize(
    "field, value",
    [
        ("min_pass_rate", -0.01),
        ("min_pass_rate", 1.01),
        ("max_pass_rate_drop", -0.01),
        ("max_pass_rate_drop", 1.01),
        ("max_regressions", -1)
    ]
)
def test_invalid_quality_gate_config(field, value):
    with pytest.raises(ValidationError) as exc_info:
        QualityGateConfig(**{field: value})

    assert exc_info.value.errors()[0]["loc"] == (field,)


@pytest.mark.parametrize(
    "field, value",
    [
        ("min_pass_rate", 0.0),
        ("min_pass_rate", 1.0),
        ("max_pass_rate_drop", 0.0),
        ("max_pass_rate_drop", 1.0),
        ("max_regressions", 0)
    ]
)
def test_quality_gate_config_boundaries(field, value):
    config = QualityGateConfig(**{field: value})

    assert getattr(config, field) == value