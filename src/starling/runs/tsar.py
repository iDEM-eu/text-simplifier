import pathlib
import json
import torch
from lambo.learning.model import LamboNetwork
from lambo.segmenter.lambo import Lambo
from lambo.subwords.model import LamboSubwordNetwork
from torch.nn import Embedding, LSTM, Linear, LogSoftmax, NLLLoss
from tools import get_hf_token

from core.simplifier import StarlingSimplifier

mode = 'test'#trial or test

if mode == 'test':
    in_file = pathlib.Path.home() / 'data' / 'starling' / 'tsar' / 'tsar2025_test_blind.jsonl'
    dump_file = pathlib.Path.home() / 'data' / 'starling' / 'tsar' / 'test_out.tsv'
elif mode == 'trial':
    in_file = pathlib.Path.home() / 'data' / 'starling' / 'tsar' / 'tsar2025_trialdata.jsonl'
    dump_file = pathlib.Path.home() / 'data' / 'starling' / 'tsar' / 'trial_out.tsv'

torch.serialization.add_safe_globals([LamboNetwork, Embedding, LSTM, Linear, LogSoftmax, NLLLoss, LamboSubwordNetwork])
lambo = Lambo.get('English')

device = torch.device("cuda") if torch.cuda.is_available() else torch.device('cpu')
access_token = get_hf_token()
selected_model = "GEMMA27B"
# selected_model = "LLAMA1B"
simplifier = StarlingSimplifier(selected_model, access_token, device)

with open(dump_file, 'w') as out:
    with open(in_file) as f:
        for i, line in enumerate(f):
            # if i > 10:
            #    break
            print(i)
            object = json.loads(line)
            print(object)
            text_id = object['text_id']
            text = object['original']
            document = lambo.segment(text)
            counter = 0
            for turn in document.turns:
                for sentence in turn.sentences:
                    counter += 1
                    responses = simplifier.simplify(sentence.text, return_all=True)
                    responses = [r for r in responses if len(r) >= (len(sentence.text) / 3)]
                    responses = [r.replace('\n', ' ').replace('\t', ' ') for r in responses]
                    print(sentence.text)
                    for response in responses:
                        print('---> ' + response)
                    out.write(text_id + '\t' + str(counter) + '\t' + sentence.text.replace('\n', ' ').replace('\t',
                                                                                                              ' ') + '\t' + '\t'.join(
                        responses) + '\n')
