import csv
import pathlib


# Just a made up dataset, composed of MLSP/MultiLS examples and some examples taken from Decidim Barcelona
# CatalanSample.tsv

def load_cat(path, evaluation):
    result = []
    if not evaluation:
        return result
    with path.open(newline='') as file:
        csvreader = csv.reader(file, delimiter='\t')
        for i,row in enumerate(csvreader):
            complex = row[0]
            simple = ""
            all_simple = [simple]
            if len(row) > 1:
                simple = row[1]
                all_simple = row[3:]
            if complex =='':
                continue
            result.append((complex, simple, all_simple))
    return result
    