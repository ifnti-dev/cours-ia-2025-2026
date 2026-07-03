import os
import sys
import json
import torch
import warnings
import unicodedata
import re
import numpy as np
from pathlib import Path

import gradio as gr

from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
)

warnings.filterwarnings("ignore")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DICT_PATH = os.path.join(BASE_DIR, "searchs", "ewe_dict.jsonl")

MODEL_DIR = None
for candidate in ["whisper-ewe-custom", "whisper-ewe-finetuned", "whisper-ewe-model"]:
    path = os.path.join(BASE_DIR, candidate)
    if os.path.exists(os.path.join(path, "config.json")):
        MODEL_DIR = path
        break
    path_zip = path + ".zip"
    if os.path.exists(path_zip):
        print(f"Zip trouvé: {path_zip} — extrayez-le d'abord dans un dossier '{candidate}'")
        sys.exit(1)

if MODEL_DIR is None:
    print("Aucun modèle trouvé.")
    print("Placez les fichiers extraits du zip dans un dossier :")
    print("  - whisper-ewe-custom/     (fine-tuning personnalisé, download_model_zip2.ipynb)")
    print("  - whisper-ewe-finetuned/  (fine-tuning BibleTTS, finetune_whisper_ewe.ipynb)")
    print("  - whisper-ewe-model/      (modèle de base, download_model_zip.ipynb)")
    sys.exit(1)

os.makedirs(MODEL_DIR, exist_ok=True)

# Utiliser le dictionnaire embarqué dans le modèle s'il existe
model_dict = os.path.join(MODEL_DIR, "ewe_dict.jsonl")
if os.path.exists(model_dict):
    DICT_PATH = model_dict

def load_model():
    print(f"Chargement du modèle depuis {MODEL_DIR} ...")
    processor = WhisperProcessor.from_pretrained(MODEL_DIR)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_DIR).to(device)
    model.generation_config.suppress_tokens = []
    model.generation_config.begin_suppress_tokens = []
    model.generation_config.forced_decoder_ids = None
    return processor, model

def load_lexicon(path=DICT_PATH):
    lexicon = {}
    if not os.path.exists(path):
        return lexicon
    with open(path) as f:
        for line in f:
            try:
                entry = json.loads(line)
                mot = entry.get("mot_ewe", "").strip()
                if mot:
                    lexicon[mot] = entry
            except json.JSONDecodeError:
                continue
    return lexicon

processor, model = load_model()
ewe_lexicon = load_lexicon()

def normalize_ewe(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFD", text)
    mapping = {"ɖ": "d", "ɛ": "e", "ɔ": "o", "ŋ": "n", "Ɛ": "E", "Ɔ": "O", "ɳ": "n", "ɣ": "g", "ʋ": "v"}
    for k, v in mapping.items():
        text = text.replace(k, v)
    text = re.sub(r"[^a-zA-Z0-9\s'.]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()

def post_correct(text: str) -> str:
    if not ewe_lexicon:
        return text
    words = text.split()
    corrected = []
    for w in words:
        clean = w.strip(".,!?;:").lower()
        if clean in ewe_lexicon:
            corrected.append(w)
        else:
            for lex_word in ewe_lexicon:
                if len(clean) > 3 and len(lex_word) > 3:
                    from difflib import SequenceMatcher
                    ratio = SequenceMatcher(None, clean, lex_word).ratio()
                    if ratio > 0.85:
                        corrected.append(lex_word)
                        break
            else:
                corrected.append(w)
    return " ".join(corrected)

def transcribe(audio_path: str) -> str:
    import librosa
    audio, sr = librosa.load(audio_path, sr=16000, mono=True)
    if audio.shape[0] == 0:
        return "Erreur: fichier audio vide"
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    input_features = inputs.input_features.to(device)
    with torch.no_grad():
        predicted_ids = model.generate(input_features, task="transcribe")
    result = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    return result

def gradio_fn(audio_file, use_normalize, use_correction):
    if audio_file is None:
        return "Veuillez uploader un fichier audio.", ""
    try:
        raw = transcribe(audio_file)
        output = f"Brute:\n{raw}\n"
        output = ""
        normalized = ""
        corrected = ""
        if use_normalize:
            normalized = normalize_ewe(raw)
            output += f"\nNORMALISER:\n{normalized}\n"
        if use_correction:
            base = normalized if use_normalize else raw
            corrected = post_correct(base)
            output += f"\nTEXT EN SORTIE:\n{corrected}\n"
        return output, "OK"
    except Exception as e:
        return f"Erreur: {e}", ""

iface = gr.Interface(
    fn=gradio_fn,
    inputs=[
        gr.Audio(type="filepath", label="Fichier audio"),
        gr.Checkbox(value=True, label="Normalisation"),
        gr.Checkbox(value=True, label="Post-correction dictionnaire"),
    ],
    outputs=[
        gr.Textbox(label="Transcription", lines=10),
        gr.Textbox(label="Statut", lines=1),
    ],
    title="Transcription Éwé",
    description="Uploader un fichier audio en éwé pour le transcrire.",
)

if __name__ == "__main__":
    iface.launch()
