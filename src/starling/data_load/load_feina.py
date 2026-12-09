import csv
import pathlib


# using data from https://huggingface.co/datasets/saul1917/FEINA
# FEINA_1.xlsx converted to tsv

def load_feina(path, evaluation):
    result = []
    with path.open(newline='') as file:
        csvreader = csv.reader(file, delimiter=',', quotechar='"')
        for i,row in enumerate(csvreader):
            complex = row[2]
            simple = row[3]
            if complex =='' or simple == '':
                continue
            #print(row[0])
            if (i % 10 == 0 and evaluation) or (i % 10 != 0 and not evaluation):
                result.append((complex, simple, [simple]))
    return result
    