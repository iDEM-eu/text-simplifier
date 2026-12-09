import time

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoProcessor
from transformers import Gemma3ForConditionalGeneration
import langdetect
from langdetect import detect
from langdetect import DetectorFactory
from pathlib import Path
import datetime
import re

from openai_harmony import load_harmony_encoding, Role, StreamableParser, HarmonyEncodingName
from starling.core.prompts import prompts

from bert_score import BERTScorer

scorer = None

def activate_scorer():
    scorer = BERTScorer(model_type='bert-base-uncased')

DetectorFactory.seed = 0
lengthTheshold = 60
bertResults = dict()

available_models = {"LLAMA1B": "meta-llama/Llama-3.2-1B-Instruct",
                    "GEMMA2B" : "google/gemma-2-2b-it",
                    "SALAMANDRA2B": "BSC-LT/salamandra-2b-instruct",
                    "LLAMA3B": "meta-llama/Llama-3.2-3B-Instruct",
                    "GEMMA4B": "google/gemma-3-4b-it",
                    "OLMO7B": "allenai/OLMo-2-1124-7B-Instruct",
                    "SALAMANDRA7B": "BSC-LT/salamandra-7b-instruct",
                    "IBERIANLLM7B": "langtech-languagemodeling/IberianLLM-7B-Instruct",
                    "LLAMA8B" : "meta-llama/Llama-3.1-8B-Instruct",
                    "GEMMA9B" : "google/gemma-2-9b-it",
                    "GEMMA12B": "google/gemma-3-12b-it",
                    "GEMMA27B": "google/gemma-3-27b-it",
                    "OPENAI20B": "openai/gpt-oss-20b"
}

list_of_erroneous_LLM_phrases = [
    "Por favor, reescriba la siguiente oracion compleja para que sea mas fácil de entender para",
    "Da una reformulacion. No genere ningun texto excepto",
    "INSTRUCCIONES PARA LA SIMPLIFICACIÓN",
    "Eres un asistente de simpl",
    "s simples y comunes",
    "acorta las oraciones condensando",
    "acortar las oraciones condensando",
    "condensando el significado",
    "modificando la disposición de las palabras",
    "Puede hacerlo reemplazando palabras",
    "Tarea:",
    "condensado el significado",
    "ha simplificado la estructura",
    "simplificada final debe ser gramaticalmente correcta",
    "Simplifica el texto original para que sea más",
    "Mantén el significado preciso, pero más simple",
    "Estructura del texto original",
    "Mantener el significado preciso",
    "cambiar la forma de las palabras",
    "la explotación o el abuso de menores",
    "Hay algo más en lo que pueda ayudarte?",
    "No puedo proporcionar ayuda con este tema",
    "No expliques los cambios que realizaste",
    "cil de entender para quienes no hablan",
    "Mantén el significado preciso, pero más simple.",
    "Puedes aplicar las siguientes estrategias de simplificación",
    "reformula o redistribuye las ideas conservando el significado",
    "cambia la forma de las palabras si esto",
    "reemplaza las palabras difíciles",
    "Simplifica el texto original para",
    "Simplificación del texto original",
    "elimina partes no esenciales o redundantes",
    "acorta las oraciones condensando el significado",
    "simplifica la estructura modificando la disposición",
    "elimina partes no esenciales o redundantes",
    "Restricciones:",
    "no puedo cumplir con esa solicitud",
    "Simplificación del texto",
    "NO añadir ejemplos ni datos no relacionados",
    "Mantener los nombres, números y fechas EXACTAMENTE",
    "Para ayudar a que la oración sea más fácil de entender, te presento",
    "Por favor, reescriba la siguiente oración compleja",
    "puedes reescribir la oración como:",
    "para reescribir la oración compleja de manera más sencilla, podemos utilizar diferentes estrategias",
    "ppuedes reescribir la oración compleja para que sea más fácil",
    "peformulaciones diferentes de la oración original",
    "por favor, redacte una nueva versión de la siguiente oración",
    "por favor, reescriba la oración dada para que sea más clara",
    "por favor, reescribe la siguiente oración compleja",
    "redacte una nueva versión de la oració",
    "La oración original es:",
    "puedes reescribir la oración para que sea más fácil",
    "La oración original: ",
    "La oración original es demasiado larga y compleja",
    "Lo siento, pero parece que no hay una oración compleja para simplificar",
    "reformulaciones de la oración original",
    "reformulaciones diferentes de la oración",
    "traduzca la oración a un idioma más sencillo",
    "La respuesta a tu pregunta es \"Salamandra\"",
    "Hoy tengo 5 reformulaciones posibles",
    "È possibile farlo sostituendo le parole complesse con sinonimi",
    "Non ho ricevuto l'input della frase complessa da semplificare",
    "La frase originale è troppo complessa e difficile da capire",
    "La frase originale è troppo breve per essere riformulata",
    "La frase originale è stata riformulata",
    "La frase originale",
    "più comprensibile",
    " parafrasare la frase",
    "modello linguistico",
    "structura del texto simplificado",
    "Soc Salamandra, un modello linguistico di IA sviluppato",
    # "'type': 'text', 'tex",
    "La frase complessa",
    "riformulazione della frase",
    "Una possibile riformulazione della frase è la ",
    "È possibile riformulare la frase in questo modo",
    "possibile riformulazione",
    "La prima riformulazione:",
    "La frase semplificata",
    "modello linguistico di IA sviluppato al BSC",
    "si chiama \"Salamandra\"",
    "Ecco cosa ho fatto",
    "Ecco cinque diverse riformulazioni",
    "reelaborazione consiste",
    "riformulazioni della frase:",
    "Ho sostituito \"",
    "La frase complessa",
    "riformulazione più semplice",
    "Ecco alcune possibili riformulazioni che",
    "La frase complessa",
    "una frase complessa",
    "rendere la frase più comprensibile",
    "centro supercomputer del Barcellona",
    "le parole complesse",
    "più facile da capire ",
    "Semplicificazione della frase",
    "Riformulazione semplificata",
    "Riformula la frase per renderla più semplice",
    "Invece di: \"",
    "Potremmo riformulare la frase",
    "NON aggiungere esempi o fatti non correlati",
    "Mantieni nomi, numeri e date ESATTAMENTE ",
    "Emetti ESATTAMENTE nel formato",
    "frase di output deve essere in italiano",
    "reserve meaning; avoid synonym drif",
    "Non spiegare quali modifiche hai apporta",
    "Restituisci una riformulazione",
    "Ejemplo de texto original",
    "rewrite the following complex sentence ",
    "The final simplified sentence needs to be grammatical",
    "Do not generate any text except the reformulations",
    "Only introduce or explain a concept if its word appears in the original",
    "Do NOT add unrelated examples or facts",
    "Keep names, numbers, and dates EXACTLY as written",
    "Output EXACTLY in the required tag format with no extra commentary",
    "The output sentence  has to be in English",
    "Do not explain what changes you made",
    "Constraints:",
    "simplified version of the given complex sentence",
    "goal is to simplify a complex sentence",
    "the sentence easier to understand",
    "we can break it down into simpler components",
    "goal is to make the language clear",
    "simplify the given complex sentence",
    "replacing difficult words with simpler alternatives",
    "removing unnecessary details",
    "simplified version of the sentence",
    "simplified version of the given sentence",
    "make it easier for non-native English speakers",
    "easier to understand for non-native English speakers",
    "Here's a simplified version",
    "Here is a simplified version of the sentence",
    "Here is a simplified version of the given",
    "sentence can be simplified as",
    "make the sentence easier",
    "Here's a rephrased version",
    "rewrite the given complex sentence into simpler",
    "reescriviu la següent frase complexa",
    "Reescriu la frase complexa en català",
    "que sigui més fàcil d'entendre per",
    "Reformuleu la següent frase complexa",
    "Dona una reformulac",
    "Reformuleu la frase",
    "Dona una reformulació",
    "Reescriu la frase complexa",
    "Frase simplificada:",
    "simplificant-la",
    "Utilitza paraules més simples",
    "Aquesta és la reformulació:",
    "Reescriu la següent frase complexa",
    "que sigui més fàcil d'entendre",
    "Divideix una frase llarga i complexa",
    "que la reformulació sigui gramatical",
    "Substitueix paraules complexes per sinònims",
    "sinònims més simples",
    "Elimina informació no important",
    "Reformulació de la frase complexa",
    "reformulació de la següent frase complexa",
    "la següent frase complexa per tal que sigui més fàcil",
    "La frase original és",
    "paraules complexes per sinònims més simples",
    "Divideu la frase en parts més simple",
    "Explicació simplificada:",
    "La frase original diu que",
    "cap text excepte les reformulacions",
    "Explicació simplificada",
    "cal simplificar una frase complexa",
    "La reformulació és:",
    "Simplifiquem la frase",
    "Explica la següent frase complexa de manera simple",
    "Explica la següent frase complexa",
    "Aquesta frase complexa",
    "Explica la frase complexa",
    "Reescriu la frase per simplificar-la",
    "Explicació simple sobre el tema",
    "per simplificar-la",
    "Elimineu informació no important",
    "Divideu una frase llarga i complexa",
    "la reformulació final sigui gramatical",
    "Reemplaça \"",
    "reformulació simplificada",
    "Reemplaça el text original",
    "Reformulació: ",
    "reescriure la frase per que sigui més fàcil",
    "per a aquells que no parlen català",
    "frase simplificada",
    "Reemplaça les paraules complexes",
    "No hi ha documents per processar",
    "s'ha de reescriure",
    "Aquí hi va la reformulació",
    "una reformulació de la frase original",
    "hereu està la reformulació",
    "No puc ajudar a reformular una pregunta",
    "No puc proporcionar ajuda en ",
    "No puc ajudar a",
    "hereu presenta la reformulació",
    "No puc ajudar a traduir o reformular",
    "No puc ajudar a crear",
    "No puc ajudar a realitzar"
]

list_of_bad_bits = [
    "Semplifica la frase:",
    "<Original>",
    "<Originale>",
    "</Originale>",
    "<Semplificato>",
    "</Semplificato>",
    "<Modificato",
    "</Modificato",
    "<Iniziale>",
    "</Iniziale>",
    "Original:",
    "INPUT",
    "**Cambios realizados:**",
    "**Cambios realizados**",
    "**Original:**",
    "**Original**",
    "**Simplificación del texto**",
    "**Texto original:**",
    "**Simplificado**",
    "**Texto original:**",
    "**Texto original**",
    "**Tarea de simplificación**",
    "**Simplificado:**",
    "</Simplificado>",
    "</Original>",
    "</Original>",
    "**INPUT:**",
    "<BR>",
    "</BR>",
    "<b>",
    "</b    >",
    "<LI>",
    "</LI>",
    "<UL>",
    "</UL>",
    "</B>",
    "<STRONG>",
    "</STRONG>",
    "< Simplificado>",
    "< Simplificado >",
    "Simplificado",
    "INPUTA:",
    "*INPUT:*",
    "*INPUT*",
    "INFORME:",
    "INPUTA\\:",
    "INFORME\\:",
    "INPUTA",
    "INFORME",
    "<Simplificado>",
    "Reformulación 1:",
    "Reformulación 2:",
    "Reformulación 3:",
    "Reformulación 4:",
    "Reformulación 5:",
    "Riformulazione 1:",
    "Riformulazione 2:",
    "Riformulazione 3:",
    "Riformulazione 4:",
    "Riformulazione 5:",
    "Risultato: ",
    "Risultato:",
    "{'type': 'text', 'text': '",
    "'{' 'type': 'text', 'text': '",
    "{' 'type': 'text', 'text': '",
    "'type': 'text', 'text': '",
    "'type': 'text', ",
    "'text': '",
    "{'text': \"",
    "{'text': ",
    "{'text':",
    "{' ",
    "'}",
    "['",
    "']",
    "Semplifica la frase: '",
    "Semplifica la frase: ",
    "Semplifica la frase",
    "La riformulazione semplificata è: \"",
    "Riformulazione semplificata: \"",
    "Riformulazione semplificata:",
    "Reescriu la frase",
    "Reformulem la següent frase: ",
]

special_char_map = {
    "\\u00ed":'í',
    "\\u00f4":'ò',
    "\\u00e0":'é',
    "\\u00f3":"ó",
    "\\u2013":"–",
    "\\u2019":"’",
    "\\u00e8":"è",
    "\\u00f9":"ù",
    "\\u00e7": "ç",
    "\\u00fa":"ú",
    "\\u00e1":"á",
    "\\u00f1":"ñ",
    "\\u00E0" :"à"
}

list_of_wrong_borders = [r"^[<\^\[]", r"[>\]\}]$"]
list_of_wrong_borders_re = [re.compile(i) for i in list_of_wrong_borders]

# Inspired with https://huggingface.co/google/gemma-3-12b-it
# More info in https://huggingface.co/docs/transformers/main/en/model_doc/gemma3

def setLengthTrheshold(n):
    global lengthTheshold
    lengthTheshold = n

def translate_special_char(string):
    for k,v in special_char_map.items():
        string = string.replace(k, v)
    return string

def bert_score_filter(responses, sentence, promptAsList):
    print(promptAsList)
    if len(sentence) > 0:
        for response in responses:
            if len(responses) > 0:
                if scorer != None:
                    P, R, F1 = scorer.score([sentence], [response])
                    P = P[0].item()
                    R = R[0].item()
                    F1 = F1[0].item()
                    print(type(P), type(R), type(F1))
                    print("Original:        ", sentence)
                    print("Part of response:", response)
                    print("Precision:", P)
                    print("Recall:", R)
                    print("F1-score:", F1)
                    if not (sentence, response) in bertResults.keys():
                        bertResults[(sentence, response)] = dict()
                    bertResults[(sentence, response)]["OrigSimpP"] = P
                    bertResults[(sentence, response)]["OrigSimpR"] = R
                    bertResults[(sentence, response)]["OrigSimpF1"] = F1
            highestP = 0
            highestR = 0
            highestF1 = 0
            for instruct in promptAsList:
                if len(instruct) > 0:
                    if scorer != None:
                        P, R, F1 = scorer.score([instruct], [response])
                        P = P[0].item()
                        R = R[0].item()
                        F1 = F1[0].item()
                        if P > highestP:
                            highestP = P
                        if R > highestR:
                            highestR = R
                        if F1 > highestF1:
                            highestF1 = F1
                        print("\tInstruction:   ", instruct)
                        print("\tPartOfResponse :", response)
                        print("\tPrecisionP:", P)
                        print("\tRecallP:", R)
                        print("\tF1-scoreP:", F1)
                bertResults[(sentence, response)]["InstSimpP"] = highestP
                bertResults[(sentence, response)]["InstSimpR"] = highestR
                bertResults[(sentence, response)]["InstSimpF1"] = highestF1
    return responses
0
def eliminate_extensive_phrase_list(responses, sentence=None):
    new_responses = []
    for response in responses:
        doInclude = True
        print("  .. ", response)
        for phrase in list_of_erroneous_LLM_phrases:
            if phrase.lower() in response.lower():
                print("    .. -> ", phrase)
                doInclude = False
        if not (sentence, response) in bertResults.keys():
            bertResults[(sentence, response)] = dict()
        bertResults[(sentence, response)]["isGood"] = doInclude
        for bit in list_of_bad_bits:
            if bit in response:
                print("    .    -> replacing ... ", bit)
                response = response.replace(bit, '')
                print("    .    -> now ... ", response)
        for xr in list_of_wrong_borders:
            response = re.sub(xr, '', response)
        if doInclude:
            new_responses.append(response)
        if "\\u" in response:
            response = translate_special_char(response)
    return new_responses

class StarlingSimplifier(object):
    def __init__(self, selected_model, access_token, device, lang="en"):
        self.lang = lang
        pretrained_model = available_models[selected_model]
        self.pretrained_model = pretrained_model
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model, token=access_token)
        self.processor = AutoProcessor.from_pretrained(pretrained_model, token=access_token)
        self.doBertScore = False
        # If CUDA device is chosen and more than one available, use all
        device_map = "auto" if device.type == 'cuda' and torch.cuda.is_available() and torch.cuda.device_count() > 1 else device
        print("Using {} device".format(device_map), device.type, torch.cuda.is_available(), torch.cuda.device_count())
        if pretrained_model.startswith('google/gemma-3'):
            self.model = Gemma3ForConditionalGeneration.from_pretrained(pretrained_model, token=access_token,
                                                                        torch_dtype=torch.bfloat16,
                                                                        device_map=device_map).eval()
        elif pretrained_model.startswith('google/gemma-2'):
            self.model = AutoModelForCausalLM.from_pretrained(pretrained_model, token=access_token,
                                                                        torch_dtype=torch.float16,
                                                                        device_map=device_map).eval()
            self.model.generation_config.pad_token_id = self.tokenizer.eos_token_id
        elif pretrained_model.startswith('openai/gpt-oss'):
            self.model = AutoModelForCausalLM.from_pretrained(pretrained_model, device_map=device_map,
                                                              token=access_token).eval()
        elif self.pretrained_model.startswith("langtech-languagemodeling/IberianLLM"):
            self.model = AutoModelForCausalLM.from_pretrained(pretrained_model, token=access_token,
                                                              torch_dtype=torch.float16,
                                                              device_map=device_map).eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(pretrained_model, torch_dtype=torch.bfloat16,
                                                              token=access_token,
                                                              device_map=device_map).eval()
            self.model.generation_config.pad_token_id = self.tokenizer.eos_token_id
        
        self.device = device
        print("Model loaded.")
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                print("Device " + str(i) + ' : ' + torch.cuda.get_device_properties(i).name)
                print("Total memory: " + str(torch.cuda.get_device_properties(i).total_memory))
                print("Reserved: " + str(torch.cuda.memory_reserved(i)))
                print("Allocated: " + str(torch.cuda.memory_allocated(i)))
        print("Model on GPU: " + str(round(100 * np.sum([param.is_cuda for param in self.model.parameters()]) / len(
            list(self.model.parameters())))) + "%")
        self.promptAsList = None
    
    def simplify(self, sentence, force_prompt=None, return_all=False, force_raw_output=False, new_tokens=1000):
        # print("Simplifying:\n" + sentence)
        # new_tokens = 1000
        # Prompt based on https://aclanthology.org/2023.emnlp-main.821/
        print("Length of input: " + str(len(sentence)))
        if len(sentence) < lengthTheshold:
            print("shorter than: " + str(lengthTheshold))
            return sentence
        if force_prompt is not None:
            prompt = force_prompt
        else:
            prompt = prompts[self.lang]
        self.promptAsList = prompt.split("\n")
        print("self.promptAsList", self.promptAsList)
        prompt += "\nINPUT:\n<INPUT>\n" + sentence + "</INPUT>" # + "\nOUTPUT:\n"
        print("prompt:",prompt)
        messages = [
            # {"role": "system","content": [{"type": "text", "text": "You are a helpful assistant."}] },
            {
                "role": "user",
                "content": (prompt if self.pretrained_model.startswith('openai/gpt-oss') else [
                    {"type": "text", "text": prompt}])
            }
        ]
        if self.pretrained_model.startswith("allenai/OLMo"):
            inputs = self.tokenizer([prompt], return_tensors='pt', return_token_type_ids=False)
        elif self.pretrained_model.startswith("BSC-LT/salamandra"):
            prompt_w_templ = [{"role": "user", "content": prompt}]
            messages = self.tokenizer.apply_chat_template(
                prompt_w_templ,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self.tokenizer.encode(messages, add_special_tokens=False, return_tensors="pt")
        elif self.pretrained_model.startswith("langtech-languagemodeling/IberianLLM"):
            prompt_w_templ = [{"role": "user", "content": prompt}]
            messages = self.tokenizer.apply_chat_template(
                prompt_w_templ,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = self.tokenizer.encode(messages, add_special_tokens=False, return_tensors="pt")
        else:
            inputs = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                   return_dict=True,
                                                   return_tensors="pt")
        if self.pretrained_model.startswith("google/gemma-3"):
            inputs = inputs.to(self.device, dtype=torch.bfloat16)
        elif self.pretrained_model.startswith("google/gemma-2"):
            inputs = inputs.to(self.device)
        elif self.pretrained_model.startswith("langtech-languagemodeling/IberianLLM"):
            inputs = inputs.to(self.device)
        else:
            inputs = inputs.to(self.device)


        if self.pretrained_model.startswith("BSC-LT/salamandra"):
            input_len = inputs.shape[-1]
        elif self.pretrained_model.startswith("langtech-languagemodeling/IberianLLM"):
            input_len = 0
            print(inputs.shape)
            input_len = inputs.shape[1]
            print(input_len)
        else:
            input_len = inputs["input_ids"].shape[-1]

        start = time.time()

        if self.pretrained_model.startswith("BSC-LT/salamandra"):
            with torch.inference_mode():
                # generation = self.model.generate(input_ids=inputs.to(self.device), max_new_tokens=200)
                generation = self.model.generate(input_ids=inputs, max_new_tokens=new_tokens, do_sample=False, top_p=None,
                                                 temperature=None)
                generation = generation[0][input_len:]
        elif self.pretrained_model.startswith("langtech-languagemodeling/IberianLLM"):
            with torch.inference_mode():
                generation = self.model.generate(input_ids=inputs, max_new_tokens=200)
        else:
            with torch.inference_mode():
                # Using greedy decoding, see others in https://huggingface.co/docs/transformers/en/generation_strategies
                generation = self.model.generate(**inputs, max_new_tokens=new_tokens, do_sample=False, top_p=None,
                                                 temperature=None)
                if not self.pretrained_model.startswith('openai/gpt-oss'):
                    generation = generation[0][input_len:]
        end = time.time()
        evaluate_time = end - start
        print("Response time: " + str(evaluate_time))
        output_text = ''
        if self.pretrained_model.startswith('openai/gpt-oss'):
            parsed = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS).parse_messages_from_completion_tokens(
                generation[0],
                role=Role.ASSISTANT)
            for m in parsed:
                if m.channel == 'final':
                    output_text += m.content[0].text
        elif self.pretrained_model.startswith('langtech-languagemodeling/IberianLLM'):
            output_text = self.tokenizer.decode(generation[0], skip_special_tokens=True)
        else:
            output_text = self.processor.decode(generation, skip_special_tokens=True)
        if force_raw_output:
            return output_text
        else:
            print("Raw output: ", output_text)
            return self.parse_responses(sentence, output_text, return_all)
    
    def parse_responses(self, sentence, output_text, return_all):
        response = output_text  # [output_text.find('OUTPUT:\n'):]
        # for end_marker in ["<eos>", "<|eot_id|>", "```<|end_of_text|>", "<end_of_turn>", "<|endoftext|>"]:
        #    if response.endswith(end_marker):
        #        response = response[0:(-(len(end_marker)))]

        # Delete the original sentence in cases where it appears in <Original>[theimpustentence]<Simplified>
        response = re.sub("(<Original>|<Originale>)(\\n|.)*(< *Simplificado>|<Simplified>|<Simplificat>|<Semplificato>)", "", response)

        #If the LLM returns a "\n" string instead of a real newline
        response = response.replace(r"\n", "\n")
        responses = response.split("\n")
        responses = [response for response in responses if not (
                response.strip() in ['', 'OUTPUT:', 'INPUT:', sentence] or response.startswith(
            'Rephrasing ') or response.startswith('Here are ') or response.startswith('Rewrite '))]
        responses = [i for i in responses if len (i) > 0]
        for i, response in enumerate(responses):
            print(i, response)
        print()
        if self.doBertScore:
            responses = bert_score_filter(responses, sentence, self.promptAsList)
        responses = eliminate_extensive_phrase_list(responses,sentence)
        responses = [response.lstrip('1234567890-').lstrip('.').lstrip() for response in responses]
        responses = [response.replace("\\'", "'") for response in responses]
        responses = [i for i in responses if len(i) > 3]
        # if (Path(langdetect.__file__).parents[0] / 'profiles' / self.lang).exists():
        #     responses = [response for response in responses if len(response) < 10 or detect(response) == self.lang]
        if return_all:
            return responses
        else:
            if len(responses) > 0:
                return responses[0]
            else:
                return sentence

