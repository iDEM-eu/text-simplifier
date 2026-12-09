import numpy as np
import torch
from tools import get_hf_token

from core.similarity import SimilarityBLEURT
from core.simplifier import StarlingSimplifier
from data_load.load_all import load

lang = "en"
data = load(lang,True)
data = data[:10]

device = torch.device("cuda") if torch.cuda.is_available() else torch.device('cpu')
access_token = get_hf_token()

selected_model = "LLAMA1B"
simplifier = StarlingSimplifier(selected_model, access_token, device)

simplifications = [simplifier.simplify(complex) for complex,_ in data]

evaluation_data = [(data[i][1],simplifications[i]) for i in range(len(data))]
similarity = SimilarityBLEURT(device)
results = similarity.assess(evaluation_data)

print(np.mean(results))
