import json


# Loading MultiCochrane corpus from https://github.com/SebaJoe/MultiCochrane/tree/main

def load_mc(path, evaluation, language):
    result = []
    with open(path / 'data' / 'MultiCochrane' / 'mc_human.json', 'r') as f:
        data = json.load(f)
    for i, item in enumerate(data):
        if 'multilingual' in item:
            if 'simple' in item['multilingual'] and language in item['multilingual']['simple'] and \
                    item['multilingual']['simple'][language]:
                simple = item['multilingual']['simple'][language][0]
                if 'complex' in item['multilingual'] and language in item['multilingual']['complex'] and \
                        item['multilingual']['complex'][language]:
                    complex = item['multilingual']['complex'][language][0]
                    if (i % 10 == 0 and evaluation) or (i % 10 != 0 and not evaluation):
                        result.append((complex, simple, [simple]))
    return result
