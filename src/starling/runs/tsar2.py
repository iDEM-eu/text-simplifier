import json
import pathlib

import torch
from transformers import pipeline
import random

random.seed(42)

mode = 'test'  # trial or test

master_path = pathlib.Path.home() / 'Dropbox' / 'UPF' / 'starling' / 'tsar'
inner_path = master_path / 'gemma10'

if mode == 'test':
    in_file = master_path / 'tsar2025_test_blind.jsonl'
    dump_file = inner_path/'test_out.tsv'
    submission_file1 = inner_path /  'starling_submission_test_selected.jsonl'
    submission_file2 = inner_path /  'starling_submission_test_last.jsonl'
    submission_file3 = inner_path /  'starling_submission_test_original.jsonl'
    submission_file4 = inner_path / 'starling_submission_test_random.jsonl'
elif mode == 'trial':
    in_file = master_path / 'tsar2025_trialdata.jsonl'
    dump_file = inner_path / 'trial_out.tsv'
    submission_file1 = inner_path / 'starling_submission_trial_selected.jsonl'
    submission_file2 = inner_path / 'starling_submission_trial_last.jsonl'
    submission_file3 = inner_path / 'starling_submission_trial_original.jsonl'
    submission_file4 = inner_path / 'starling_submission_trial_random.jsonl'

variants = {}

with open(in_file) as f:
    for line in f:
        object = json.loads(line)
        text_id = object['text_id']
        target = object['target_cefr']
        original = object['original']
        variants[text_id] = {'cefr': target, 'original': original}

with open(dump_file) as f:
    for line in f:
        parts = line.strip().split('\t')
        id = parts[0]
        index = int(parts[1]) - 1
        simplifications = parts[2:]
        variants[id][index] = simplifications

cefr_labeler1 = pipeline(task="text-classification",
                         model="AbdullahBarayan/ModernBERT-base-doc_en-Cefr")  # ,device=torch.device('cpu'))
cefr_labeler2 = pipeline(task="text-classification",
                         model="AbdullahBarayan/ModernBERT-base-doc_sent_en-Cefr")  # ,device=torch.device('cpu'))
cefr_labeler3 = pipeline(task="text-classification",
                         model="AbdullahBarayan/ModernBERT-base-reference_AllLang2-Cefr2")  # ,device=torch.device('cpu'))

with open(submission_file1, 'w') as f1:
    with open(submission_file2, 'w') as f2:
        with open(submission_file3, 'w') as f3:
            with open(submission_file4, 'w') as f4:
                for id in variants:
                    print(id)
                    cefr = variants[id]['cefr'].upper()
                    best_text = ''
                    last_text = ''
                    random_text = ''
                    i = 0
                    while i in variants[id]:
                        if i not in variants[id]:
                            break
                        simplifications = variants[id][i]
                        output = [model(simplifications) for model in [cefr_labeler1, cefr_labeler2, cefr_labeler3]]
                        highest_cefr_prob = -1.0
                        best_simplification = ''
                        for j in range(len(simplifications)):
                            cefr_output_here = max([(o[j]['score'] if o[j]['label'] == cefr else 0.0) for o in output])
                            if cefr_output_here > highest_cefr_prob:
                                highest_cefr_prob = cefr_output_here
                                best_simplification = simplifications[j]
                        best_text += best_simplification + ' '
                        last_text += simplifications[-1] + ' '
                        random_text += random.choice(simplifications)+' '
                        i = i + 1
                    best_text = best_text.strip()
                    last_text = last_text.strip()
                    random_text = random_text.strip()
                    original = variants[id]['original']
                    f1.write(json.dumps({'text_id': id, 'simplified': best_text}) + '\n')
                    f2.write(json.dumps({'text_id': id, 'simplified': last_text}) + '\n')
                    f3.write(json.dumps({'text_id': id, 'simplified': original}) + '\n')
                    f4.write(json.dumps({'text_id': id, 'simplified': random_text}) + '\n')
