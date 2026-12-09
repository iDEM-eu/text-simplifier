import csv
import pathlib


# using data from https://hilab.di.ionio.gr/index.php/en/datasets/
# Greek text simplification Wikipedia Dataset converted to csv

def load_gtsd(path, evaluation):
    result = []
    i=0
    with path.open(newline='') as file:
        csvreader = csv.reader(file, delimiter=',', quotechar='"')
        for row in csvreader:
            title, paragraph, complex1, simple1, complex2, simple2, complex3, simple3, complex4, simple4, complex5, simple5, dummy = row
            if title == "Τίτλος":
                continue
            for complex,simple in [(complex1,simple1),(complex2,simple2),(complex3,simple3),(complex4,simple4),(complex5,simple5)]:
                if complex =='' or simple == '':
                    break
                else:
                    if (i % 10 == 0 and evaluation) or (i % 10 != 0 and not evaluation):
                        result.append((complex, simple,[simple]))
                    i+=1
    return result
