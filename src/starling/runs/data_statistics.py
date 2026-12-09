import numpy as np

from data_load.load_all import languages, load

for language in languages:
    print(f'{language}\t',end='')
    for evaluation in [False, True]:
        data= load(language, evaluation)
        print(len(data), end='\t')
        if evaluation:
            mean_words_before = int(np.mean([sentence[0].count(' ') for sentence in data]))
            mean_words_after = int(np.mean([sentence[1].count(' ') for sentence in data]))
            print(f'{mean_words_before}\t{mean_words_after}', end='')
    print()