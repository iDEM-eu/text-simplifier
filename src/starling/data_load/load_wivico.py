import pathlib


# using data from https://github.com/lormaechea/wivico/blob/main/wivico_v.2/wivico_dataset_v2.tar.gz

def load_wivico(path, evaluation):
    result = []
    with path.open() as file:
        for i, line in enumerate(file):
            wiki_sent, viki_sent, wiki_simple, viki_simple, complexified = line.strip().split("\t")
            if wiki_sent == "wiki_sent":
                continue
            # Only taking cases when the original sentense is complex, the new one simple
            # and the complexity did not increase
            if wiki_simple == "0" and viki_simple == "1" and complexified == "0":
                # Using every tenth case for evaluation
                if (i % 10 == 0 and evaluation) or (i % 10 != 0 and not evaluation):
                    result.append((wiki_sent, viki_sent, [viki_sent]))
    return result
