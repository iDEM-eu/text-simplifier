import torch

from core.similarity import SimilarityBLEURT
from core.simplifier import StarlingSimplifier
from tools import get_device

device = torch.device("cuda") if torch.cuda.is_available() else torch.device('cpu')
access_token = get_hf_token()
selected_model = "GEMMA12B"

simplifier = StarlingSimplifier(selected_model, access_token, device)

input_text = "A catastrophic security leak is triggering bipartisan outrage after the Atlantic revealed that senior \
Trump administration officials accidentally broadcast highly sensitive military plans through a Signal group chat with \
a journalist reading along."

response = simplifier.simplify(input_text)

another_response = "I have no idea what you're talking about."

print(response)

similarity = SimilarityBLEURT(device)

score = similarity.assess([(input_text, response),(input_text,another_response)])

print(score)

