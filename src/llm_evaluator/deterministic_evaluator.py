from decimal import Decimal, InvalidOperation
import json
import re
def numeric_equal(expected:str,actual:str) -> bool:
    try:
        num_expected = Decimal(expected)
        num_actual = Decimal(actual)

        if not num_expected.is_finite() or not num_actual.is_finite():
            return False

        return num_expected == num_actual
    
    except InvalidOperation:
        return False

def exact_match(expected:str,actual:str) -> bool:
    return expected == actual

def json_exact(expected:dict | str,  actual: str) -> bool:
    try:
        if isinstance(expected,str):
             expected = json.loads(expected)
        json_actual = json.loads(actual)

        if not isinstance(expected,dict) or not isinstance(json_actual,dict):
             return False

        return expected == json_actual
              
    except json.JSONDecodeError:
            return False

def two_sentences_and_phrase(actual:str,phrase:str) -> bool:
     if not actual.strip() or not phrase.strip():
          return False
     
     phrase_lower = phrase.strip().casefold()
     num_sentences = len(re.findall(r'[.?!]',actual))

     return phrase_lower in actual.casefold() and num_sentences == 2

def evaluate_deterministic(
          expected: str | dict,
          actual: str,
          validation_rule: str

) -> bool:
          if validation_rule == "numeric_equal":
                return numeric_equal(expected,actual)
          elif validation_rule == "exact_match":
                return exact_match(expected,actual)
          elif validation_rule == "json_exact":
               return json_exact(expected,actual)
          elif validation_rule.startswith("two_sentences_and_phrase:"):
               return two_sentences_and_phrase(actual,phrase=validation_rule.split(":",1)[1])
          else:
            raise ValueError(f"Rule not supported {validation_rule}")