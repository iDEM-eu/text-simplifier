import torch
import pathlib
import argparse
from tools import get_hf_token

import sys,os,time

sys.path.append(os.getcwd())
try:
    from core.simplifier import StarlingSimplifier
    from data_load.load_all import load
    from core.idemprompts import lang_prompts, instruction_promts
except:
    try:
        from starling.core.simplifier import StarlingSimplifier
        from starling.data_load.load_all import load
        from starling.core.idemprompts import lang_prompts, instruction_promts
    except:
        from ..simplifier import StarlingSimplifier
        from ..data_load.load_all import load
        from ..core.idemprompts import lang_prompts, instruction_promts

selected_model = "LLAMA3B"
lang = "es"
max_data = 0
output_path = None
infile = None

if sys.argv.__len__() > 1:
    lang = sys.argv[1]

if sys.argv.__len__() > 2:
    selected_model = sys.argv[2]

prompt_family = "bless"
#prompt_family = "hayakawaetaltsar25"


print(sys.argv, file=sys.stderr)

if "--model_name" in sys.argv:
    argParser = argparse.ArgumentParser()
    argParser.add_argument("--lang", help="language code", default="es")
    argParser.add_argument("--model_name", help="the model name", default="LLAMA1B")
    args = argParser.parse_args()
    print(args)
    print(args.model_name,args.lang)

    selected_model = args.model_name
    lang = args.lang
    print(selected_model,lang)

#### The old position specific way of passing arguments

device = torch.device("cuda") if torch.cuda.is_available() else torch.device('cpu')
access_token = get_hf_token()

print("Running experiments with:  ", selected_model)
print("Language:                  ", lang)
print("Output path:               ", str(output_path))
t0 = time.time()
simplifier = StarlingSimplifier(selected_model, access_token, device, lang)
t1 = time.time()
print("Time to load model:        ", t1-t0)

simplifications = []

if lang == "it":
    prompt = lang_prompts[prompt_family][lang]
elif lang == "en":
    prompt = lang_prompts[prompt_family][lang]
elif lang == "ca":
    prompt = lang_prompts[prompt_family][lang]
else:
    prompt = lang_prompts[prompt_family][lang] + instruction_promts[lang]
prompt = prompt.encode("utf-8")
prompt = prompt.decode("utf-8")

while True:
    complex = input("enter a sentence:")
    solution = simplifier.simplify(complex, force_prompt=prompt, return_all=True, new_tokens=1000)
    solution = [x for x in solution if len(x) > 3]
    solution = "<newline>".join(solution)
    print(len(solution))
    print(len(solution) < 10)
    if len(solution) < 10:
        solution = complex
    print("_______")
    print("solution:")
    print(">",solution,"<")
    print("____________________________\n")

