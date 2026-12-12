import pytest
from llm_evaluator.evaluation.deterministic_evaluator import numeric_equal, exact_match, json_exact, two_sentences_and_phrase, evaluate_deterministic

@pytest.mark.parametrize(
    "expected,actual,result",
    [
        ("4", "4", True),
        ("4", "4.0", True),
        ("4", "5", False),
        ("4", "four", False),
        ("4", "The answer is 4", False),
        ("NaN", "NaN", False),
        ("Infinity", "Infinity", False),
        ("0.1", "0.10", True),
        ("1e3", "1000", True),
    ]
)
def test_numeric_equal(expected,actual,result):
    assert numeric_equal(expected,actual) == result 


@pytest.mark.parametrize(
    "expected,actual,result",
    [
        ("Transformer","Transformer",True),
        ("Trasnsofrmer","transformer",False),
        ("Trasnsofrmer","Transformer ",False),
        ("True","true",False),
        ("","",True),
        ("4","4.0",False)
    ]
)
def test_exact_match(expected,actual,result):
    assert exact_match(expected,actual) == result

@pytest.mark.parametrize(
    "expected,actual,result",
    [
        ({"a":1,"b":2},'{"a":1,"b":2}',True),
        ({"a":1},'{"a":2}',False),
        ({"a":1},'{"b":2}',False),
        ({"a":1},'Invalid Json',False),
        ({"a":1,"b":2},'{"b":2,"a":1}',True)
    ]

)
def test_json_exact(expected,actual,result):
    assert json_exact(expected,actual) == result

@pytest.mark.parametrize(
        "sentence,phrase,result",
        [
            ("Attention weights matter. They control aggregation.","attention weights",True),
            ("Attention weights matter.","attention weights",False),
            ("Attention weights matter. They control aggregation. This is useful.","attention weights",False),
            ("Attention determines relevance. It controls aggregation.","attention weights",False),
            ("ATTENTION WEIGHTS matter! They control aggregation.","attention weights",True),
            ("Attention weights matter. They control aggregation.","",False),
            ("","attention weights",False),
            ("Attention weights matter. They control aggregation."," attention weights ",True),

        ]
)
def test_two_sentences_and_phrase(sentence,phrase,result):
    assert two_sentences_and_phrase(sentence,phrase) == result


@pytest.mark.parametrize(
    "expected,actual,validation_rule,result",
    [
        ("4","4.0","numeric_equal",True),
        ("4","5","numeric_equal",False),
        ("Transformer","Transformer","exact_match",True),
        ("Transformer","transformer","exact_match",False),
        ({"a":1},'{"a":1}',"json_exact",True),
        ({"a":1},'{"a":2}',"json_exact",False),
        ("unused","Attention weights matter. They control aggregation.","two_sentences_and_phrase:attention weights",True),
        ("unused","Attention weights matter.","two_sentences_and_phrase:attention weights",False)
    ]
)
def test_evaluate_deterministic(expected,actual,validation_rule,result):
    assert evaluate_deterministic(expected,actual,validation_rule) == result