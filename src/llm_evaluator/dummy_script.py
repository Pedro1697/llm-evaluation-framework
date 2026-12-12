from .models import GoldenTestCase
from .llm_judge import judge_chain, evaluate_llm_judge
from dotenv import load_dotenv

load_dotenv()
"""
test_data = {
    "id": "ATT_002",
    "category": "factual",
    "question": "What is an attention weight?",
    "expected_answer": "An attention weight represents the relative importance assigned to a value for a given query, typically obtained by normalizing compatibility scores.",
    "evaluation_type": "deterministic",
    "source_url": "https://d2l.ai/chapter_attention-mechanisms-and-transformers/attention-pooling.html",
    "validation_rule": "numeric_equal"
  }
  """

test_data = {
    "id": "ATT_001",
    "category": "factual",
    "question": "What are the roles of queries, keys, and values in attention?",
    "expected_answer": "Queries specify what to retrieve, keys are compared with queries to compute attention weights, and values are aggregated using those weights.",
    "evaluation_type": "llm_judge",
    "source_url": "https://d2l.ai/chapter_attention-mechanisms-and-transformers/queries-keys-values.html"
  }

test_case = GoldenTestCase.model_validate(test_data)

print(test_case)

print("------------------------------------------------")

"""
judge_data = {
    "question": "What are the roles of queries, keys, and values in attention?",
    "expected": "Queries specify what to retrieve, keys determine relevance, and values provide the information being aggregated.",
    "actual": "Queries represent the information being sought, keys help calculate attention weights, and values contain the information combined using those weights."
}


llm_judge = judge_chain.invoke(judge_data)

print(llm_judge)
print("------------------------------------------------")

print(type(llm_judge))

"""

actual =  "Queries represent the information being sought, keys help calculate attention weights, and values contain the information combined using those weights."

result = evaluate_llm_judge(test_case,actual)

print(result.passed)

print(result.reason)
