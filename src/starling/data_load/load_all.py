import pathlib

from data_load.load_Arabic import load_awl, load_aewsew
from data_load.load_GTSD import load_gtsd
from data_load.load_SGC import load_sgc
from data_load.load_asset import load_asset
from data_load.load_feina import load_feina
from data_load.load_mc import load_mc
from data_load.load_simpitiki import load_simpitiki
from data_load.load_wivico import load_wivico
from data_load.load_cat import load_cat
import sys

data_path = pathlib.Path.home() / "data" / "starling" / "corpora"

languages = ['en', 'fr', 'it', 'es', 'ar', 'fa', 'de', 'el', 'ca']

def load(language, evaluation):
    if language == "en":
        data = load_asset(data_path / "asset-main", evaluation)
    elif language == "fr":
        data = load_wivico(data_path / "wivico_dataset_v2.tsv", evaluation)
    elif language == "it":
        data = load_simpitiki(data_path / "simpitiki-master", evaluation)
    elif language == "es":
        data = load_feina(data_path / "FEINA_1.csv", evaluation)
    elif language == "ar":
        #data = load_awl(data_path / "Arabic-EW-SEW-and-WikiLarge-datasets-main", evaluation)
        data = load_aewsew(data_path / "Arabic-EW-SEW-and-WikiLarge-datasets-main", evaluation)
    elif language == "fa":
        data = load_mc(data_path / "MultiCochrane-main", evaluation,"fa")
    elif language == "de":
        data = load_sgc(data_path / "Simple-German-Corpus", evaluation)
    elif language == "el":
        data = load_gtsd(data_path / "Greek Text Simplification dataset from Wikipedia.csv", evaluation)
    elif language == "ca":
        data = load_cat(data_path / "CatalanSample.tsv", evaluation)
    return data

