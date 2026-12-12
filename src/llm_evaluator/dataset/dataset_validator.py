from .models import GoldenTestCase

def validate_dataset(dataset: list[dict]) -> list[GoldenTestCase]:
    validate_testcases = []
    seen_ids = set()

    if not dataset:
        raise ValueError("Golden dataset is empty")
    for testcase in dataset:

        valid_testcase = GoldenTestCase.model_validate(testcase)

        if valid_testcase.id not in seen_ids:
            seen_ids.add(valid_testcase.id)
            validate_testcases.append(valid_testcase)
        else:

            raise ValueError(f"The id {valid_testcase.id} is duplicated ")

    return validate_testcases
