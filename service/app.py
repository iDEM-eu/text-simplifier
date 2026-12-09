import os
from pathlib import Path

import torch
from flask import Flask, jsonify, request
import sys

# add ../src to sys.path
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.append(str(SRC))

from starling.core.simplifier import StarlingSimplifier
from starling.core.idemprompts import lang_prompts, instruction_promts
# ------------------------------------------------
# Config
# ------------------------------------------------
SELECTED_MODEL = "LLAMA3B"
LANG = "en"

prompt_family = "bless"

def get_hf_token():
    """
    Try to read the Hugging Face token from:
      1. Docker secret: /run/secrets/hugging_face_token
      2. Environment variable: HUGGING_FACE_TOKEN
    """
    for location in ["/run/secrets/hugging_face_token", "secrets/hugging_face_token"]:
        if os.path.exists(location):
            with open(location, 'r') as f:
                file_content = f.read()
            return file_content.strip()

    token = os.getenv("HUGGING_FACE_TOKEN")
    if token:
        return token.strip()

    raise RuntimeError(
        "No Hugging Face token found. "
        "Provide it via Docker secret 'hugging_face_token' "
        "or env var HUGGING_FACE_TOKEN."
    )

# ------------------------------------------------
# Model init
# ------------------------------------------------
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
access_token = get_hf_token()

simplifier = StarlingSimplifier(SELECTED_MODEL, access_token, device, LANG)

# ------------------------------------------------
# Flask app
# ------------------------------------------------
app = Flask(__name__)


@app.route("/", methods=["GET"])
def index():
    # Simple HTML form for manual testing
    return """
    <html>
      <head>
        <title>Text Simplifier</title>
      </head>
      <body>
        <h1>Text Simplifier</h1>
        <form action="/simp" method="get">
          <label for="text">Enter a sentence to simplify:</label><br><br>
          <textarea name="text" rows="4" cols="60"></textarea><br><br>
          <button type="submit">Simplify</button>
        </form>
        <p>Or POST JSON to <code>/simp</code> with <code>{"text": "..."}</code>.</p>
      </body>
    </html>
    """


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/simp", methods=["GET", "POST"])
def simp():
    errortype = "error type: "
    """
    Two ways to call:

    1) GET /simp?text=Your+sentence+here
    2) POST /simp  with JSON: { "text": "Your sentence here" }
    """
    if request.method == "POST":
        if not request.is_json:
            return jsonify({"error": "Expected application/json with field 'text'."}), 400

        data = request.get_json(silent=True) or {}
        complex_text = data.get("text")
        LANG = data.get("lang", None)
        LANG = str(LANG)
        print("passed language:", LANG)
        try:
            print("passed language:", data.get("lang"))
        except ValueError:
            print("No language provided")
        errortype += LANG
        if not LANG:
            LANG = "en"

    else:  # GET
        complex_text = request.args.get("text", None)
        LANG = request.args.get("lang", None)
        print("passed language:", LANG)
        errortype += LANG
        if not LANG:
            LANG = "en"

    if not complex_text:
        return jsonify({"error": f"No text provided. Use 'text' field.{str(data)}"}), 400

    if LANG == "it":
        prompt = lang_prompts[prompt_family][LANG]
    elif LANG == "en":
        prompt = lang_prompts[prompt_family][LANG]
    elif LANG == "ca":
        prompt = lang_prompts[prompt_family][LANG]
    elif LANG in lang_prompts[prompt_family].keys():
        prompt = lang_prompts[prompt_family][LANG] + instruction_promts[LANG]
    else:
        prompt = lang_prompts[prompt_family]["en"] + instruction_promts["en"]
    print("language is: ", LANG)
    print("complex text is: ", complex_text)

    errortype += prompt

    try:
        simplified = simplifier.simplify(complex_text, force_prompt=str(prompt))
        return jsonify(
            {
                "language": LANG,
                "input": complex_text,
                "simplified": simplified,
                "model": SELECTED_MODEL

            }
        )
    except Exception as e:
        return jsonify({"error": errortype}), 500


if __name__ == "__main__":
    # For local dev. In production we’ll use gunicorn/uwsgi.
    app.run(host="0.0.0.0", port=5001, debug=True)
