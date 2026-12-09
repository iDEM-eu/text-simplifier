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
