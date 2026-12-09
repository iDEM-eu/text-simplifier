# Loading Arabic corpus from https://github.com/SuhaSaleh/Arabic-EW-SEW-and-WikiLarge-datasets

def load_awl(path, evaluation):
    if not evaluation:
        raise RuntimeError("No training data available for this language.")
    result = []
    complex_sents = [line.strip() for line in open(path / "Arabic WikiLarge" / "normal.testing.txt", "r").readlines()]
    simple_sents = [line.strip() for line in open(path / "Arabic WikiLarge" / "simple.testing.txt", "r").readlines()]
    # using just the first of 8 simplifications
    for i in range(len(complex_sents)):
        result.append((complex_sents[i], simple_sents[i * 8],
                       [simple_sents[i * 8], simple_sents[i * 8 + 1], simple_sents[i * 8 + 2], simple_sents[i * 8 + 3],
                        simple_sents[i * 8 + 4], simple_sents[i * 8 + 5], simple_sents[i * 8 + 6],
                        simple_sents[i * 8 + 7]]))
    return result


def load_aewsew(path, evaluation):
    result = []
    if not evaluation:
        return result
    # Ignoring 'validation' data
    if evaluation:
        complex_sents = [line.strip() for line in open(path / "Arabic EW-SEW" / "normal.testing.txt", "r").readlines()]
        simple_sents = [line.strip() for line in open(path / "Arabic EW-SEW" / "simple.testing.txt", "r").readlines()]
    else:
        complex_sents = [line.strip() for line in open(path / "Arabic EW-SEW" / "normal.training.txt", "r").readlines()]
        simple_sents = [line.strip() for line in open(path / "Arabic EW-SEW" / "simple.training.txt", "r").readlines()]
    for i in range(len(complex_sents)):
        result.append((complex_sents[i], simple_sents[i], [simple_sents[i]]))
    return result
