import pathlib


# using data from https://github.com/buschmo/Simple-German-Corpus

def load_sgc(path, evaluation):
    result = []
    data_path = path / 'results' / 'hand_aligned'
    for complex_path in data_path.glob('*.normal'):
        simple_path = pathlib.Path(str(complex_path).replace('.normal', '.simple'))
        complex_sents = [line.strip() for line in open(complex_path, "r").readlines()]
        simple_sents = [line.strip() for line in open(simple_path, "r").readlines()]
        i_c = 1
        i_s = 1
        prev_complex = complex_sents[0]
        prev_simple = [simple_sents[0]]
        while i_c < len(complex_sents) and i_s < len(simple_sents):
            complex_sent = complex_sents[i_c]
            simple_sent = simple_sents[i_s]
            if complex_sent == prev_complex:
                prev_simple.append(simple_sent)
            else:
                result.append((prev_complex, '\n'.join(prev_simple),['\n'.join(prev_simple)]))
                prev_complex = complex_sent
                prev_simple = [simple_sent]
            i_c += 1
            i_s += 1
        result.append((prev_complex, '\n'.join(prev_simple),['\n'.join(prev_simple)]))
    result_final = [result[i] for i in range(len(result)) if
                    ((i % 10 == 0 and evaluation) or (i % 10 != 0 and not evaluation))]
    return result_final
