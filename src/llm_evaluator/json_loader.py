import json


def load_dataset(file_path,encoding="utf-8"):
    with open(file_path,'r') as f:
        j = json.load(f)

    return j