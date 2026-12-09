import torch
import pathlib
import argparse

import sys,os,time
import csv
import pandas as pd
import traceback
from tools import get_hf_token

sys.path.append(os.getcwd())
try:
    from core.simplifier import StarlingSimplifier, bertResults, lengthTheshold, setLengthTrheshold
    from data_load.load_all import load
    from core.idemprompts import lang_prompts, instruction_promts
except:
    print(20*"*")
    print(traceback.format_exc())
    print(20*"*")
    try:
        from starling.core.simplifier import StarlingSimplifier, bertResults, lengthTheshold, setLengthTrheshold
        from starling.data_load.load_all import load
        from starling.core.idemprompts import lang_prompts, instruction_promts
    except:
        print(20 * "*")
        print(traceback.format_exc())
        print(20 * "*")
        from ..simplifier import StarlingSimplifier, bertResults, lengthTheshold, setLengthTrheshold
        from ..data_load.load_all import load
        from ..core.idemprompts import lang_prompts, instruction_promts

selected_model = "LLAMA1B"
lang = "es"
max_data = 0
output_path = None
infile = None

prompt_family = "bless"

print(sys.argv, file=sys.stderr)
argParser = argparse.ArgumentParser()
argParser.add_argument("--max_data", help="the maximum number of sentences to be processed, to avoid long processing "
                                          "time in development", default=0)
argParser.add_argument("--out_path", help="the path to where the output will be saved", default=output_path)
argParser.add_argument("--lang", help="language code", default="es")
argParser.add_argument("--model_name", help="the model name", default="LLAMA1B")
argParser.add_argument("--sent_col_name", help="the name of the column that hold the original sentences", default=None)
argParser.add_argument("--instructionprompt", action=argparse.BooleanOptionalAction,help="wether or not to use full instructions in the prompt")
argParser.add_argument("--allow_newlines", help="allow for newlines in input sentences", default=False, action="store_true")
argParser.add_argument("infiles", nargs="*")
args = argParser.parse_args()


print(args)

selected_model = args.model_name
lang = args.lang
output_path = args.out_path
max_data = args.max_data

device = torch.device("cuda") if torch.cuda.is_available() else torch.device('cpu')
access_token = get_hf_token()
print("Running experiments with:  ", selected_model)
print("Language:                  ", lang)
print("Output path:               ", str(output_path))
t0 = time.time()
simplifier = StarlingSimplifier(selected_model, access_token, device, lang)
simplifier.doBertScore = False
t1 = time.time()
print("Time to load model:        ", t1-t0)

outfileExtensionInstructions = ""

if lang == "it":
    prompt = lang_prompts[prompt_family][lang]
elif lang == "en":
    prompt = lang_prompts[prompt_family][lang]
elif lang == "ja":
    prompt = lang_prompts[prompt_family][lang]
    print("setLengthTrheshold(8)")
    setLengthTrheshold(8)
elif lang == "ca":
    prompt = lang_prompts[prompt_family][lang]
else:
    print(lang_prompts, prompt_family, lang)
    prompt = lang_prompts[prompt_family][lang]
if args.instructionprompt:
    prompt = lang_prompts[prompt_family][lang] + instruction_promts[lang]
    outfileExtensionInstructions = "_explinstr"
print("prompt:",prompt)
print("_______")

for infile in args.infiles:
    simplifications = []
    line_count = 0
    print("##########################")
    print("Reading file:", infile)
    print("##########################")
    df = pd.read_csv(infile, header=0)
    # with open(infile, mode='r') as csv_file:
    #     csv_reader = csv.DictReader(csv_file)
    #     print(df.columns)
    #     print(df.head())
    #     print()
    textfieldname = None
    if "original_text" in df.columns:
        textfieldname = "original_text"
    elif "paragraph" in df.columns:
        textfieldname = "paragraph"
    elif "sentence" in df.columns:
        textfieldname = "sentence"
    elif "text" in df.columns:
        textfieldname = "text"

    for i in ["original_text", "paragraph", "sentence", "text"]:
        if i in df.columns:
            textfieldname = i

    if textfieldname is None:
        print("No name of the column containing the original text was given with --sent_col_name and no column was found corresponding to standard naming (['original_text', 'paragraph', 'sentence', 'text'])")
        sys.exit()

    #Override the name of the column containing the original sentences
    if args.sent_col_name is not None:
        textfieldname = args.sent_col_name

    sentences = df[textfieldname].values.tolist()
    output_list = list()
    for input in sentences:
        print("input segment", input)
        solution = []
        if not isinstance(input, str):
            print("input is not a string", input, type(input))
        if args.allow_newlines:
            sentences = [str(input)]
        else:
            sentences = input
        sentences = str(input).split("\n")
        for sentence in sentences:
            print("sentence:", sentence, type(sentence))
            solution_part = ""
            try:
                solution_part = simplifier.simplify(sentence, force_prompt=prompt, return_all=True, new_tokens=500)
            except:
                pass
            if str(type(solution_part)) == "<class 'str'>":
                solution_part = [solution_part]
            solution += solution_part
        # solution = [x for x in solution if len(x) > 3]
        # solution = "<newline>".join(solution)
        print("_____________________________________")
        print("<<<<")
        print("complex: ", sentence)
        print(solution, type(solution))
        if str(type(solution)) == "<class 'list'>":
            solution = "\n".join(solution)
        if len(solution) < 3:
            solution = input
        simplifications.append(solution)
        print("Solution: ||", solution, "||", sep="")
        print(">>>>")
        print()
        line_count += 1
        if line_count > int(max_data):
            if int(max_data) > 0:
                print("Maximum number of sentences reached, ", line_count, max_data)
                break
    print(f'Processed {line_count} lines.')

        # line_count = 0
        # fieldnames = []
        # output_list = list()
        # for row in csv_reader:
        #     if line_count == 0:
        #         print(", ".join(row), ", simplification", sep="")
        #         fieldnames = list(row.keys())
        #         print(fieldnames, type(fieldnames))
        #         fieldnames.append("simplification")
        #         line_count += 1
        #         print()
        #         # for i in fieldnames:
        #         #     print(row[i], end=",")
        #     else:
        #         complex = row["original_text"]
        #         if len(complex) > 15:
        #             solution = simplifier.simplify(complex, force_prompt=prompt, return_all=True, new_tokens=200)
        #             solution = [x for x in solution if len(x) > 3]
        #             solution = "<newline>".join(solution)
        #             print("_____________________________________")
        #             print("<<<<")
        #             print("complex: ", complex)
        #             if len(solution) < 10:
        #                 solution = complex
        #             simplifications.append(solution)
        #             row["simplification"] = solution
        #             output_list.append(row)
        #             print("Solution: ||", solution, "||", sep="")
        #             print(">>>>")
        #             print()
        #         else:
        #             simplifications.append(complex)
        #         line_count += 1
        #         if line_count > int(max_data):
        #             if max_data > 0:
        #                 print("Maximum number of sentences reached, ", line_count, max_data)
        #                 break
        # print(f'Processed {line_count} lines.')

    t2 = time.time()

    # simplifications = [i.replace("\n", " ---- ") for i in simplifications]

    # for index, sent in enumerate(simplifications):
    #     print(data[index])
    #     print(index, sent)
    #     print(sent)
    #     print(sent)

    print("No. simplifications (out):",len(simplifications), "No. sentences (in)",len(sentences))
    df["idem_simplification"] = simplifications
    outfile = f"{output_path}/outputs_{infile}_{selected_model}_{lang}{outfileExtensionInstructions}.csv"
    print("Writing file:", outfile)
    outdir = os.path.dirname(outfile)
    print("Writing output to:  ", outdir, outfile)
    if not os.path.exists(outdir):
        os.makedirs(outdir)
    df.to_csv(outfile, index=False)

    print("Time to run experiment:    ", t2 - t1)
    print("Average time per instance: ", float(t2 - t1) / len(simplifications))

    # if output_path is not None:
    #     basename = os.path.basename(infile)
    #     print("Writing output to: ", f"{output_path}/outputs_{basename}_{selected_model}_{lang}_{prompt_family}.tsv")
    #     with open(f"{output_path}/{basename}_{selected_model}_{lang}_{prompt_family}.tsv", "w") as outputfile:
    #         outputfile.write(", ".join(fieldnames))
    #         outputfile.write("\n")
    #         # Escape quotes for the tsv format
    #         for row in output_list:
    #             row["simplification"] = f"\"{row['simplification']}\""
    #             row["sentence"] = f"\"{row['sentence']}\""
    #             for i in fieldnames:
    #                 outputfile.write(f"{row[i]}, ")
    #             outputfile.write("\n")
        # with open('employee_file.csv', mode='w') as employee_file:
        #     writer = csv.writer(employee_file, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)
        #     for row in output_list:
        #         outrow = [i for i in row]
        #         writer.writerow(outrow)
                # for x in [data[i][0], simplifications[i], all_references, first_reference]:
                #     x = str(x)
                #     x = x.replace('"', '""')
                # if len(simplifications[i]) > 0:
                #     outputfile.write(f"{str(data[i][0])}\t{str(simplifications[i])}\t{first_reference}\n")
                # else:
                #     outputfile.write(f"{str(data[i][0])}\t{data[i][0]}\t{first_reference}\n")


    # BertScoreTable = list()
    # listOFields = ["InstSimpP", "InstSimpR", "InstSimpF1", "OrigSimpP", "OrigSimpR", "OrigSimpF1"]
    #
    # for key in bertResults.keys():
    #     for field in listOFields:
    #         if field not in bertResults[key].keys():
    #             bertResults[key][field] = None
    #     newList = [key[0], key[1]]
    #     for field in listOFields:
    #         newList.append(bertResults[key][field])
    #     if bertResults[key]["isGood"]:
    #         newList.append(True)
    #     else:
    #         newList.append(False)
    #     BertScoreTable.append(newList)
    #
    # for i in BertScoreTable:
    #     print(len(i))
    #     print(i)
    #
    # cols = ["Original", "Prediction"] + listOFields + ["isGoodSimp"]
    # df = pd.DataFrame(BertScoreTable, columns=cols)
    #
    # import numpy as np
    # df = df.replace({None: np.nan})  # Replacing None with NaN for missing values
    # print(df.head())
    # df.to_csv("bertScores.tmp.csv", sep=',', header=True)
