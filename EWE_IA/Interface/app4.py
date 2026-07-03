import os
import sys
import json
import shutil
import subprocess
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

# ---------------------------------------------------------------------------
# Dossier de collecte des nouvelles données (audio + transcriptions corrigées)
# ---------------------------------------------------------------------------
DATASET_DIR = os.path.join(BASE_DIR, "dataset_collect")
AUDIO_DIR = os.path.join(DATASET_DIR, "audio")
JSONL_PATH = os.path.join(DATASET_DIR, "transcriptions.jsonl")
os.makedirs(AUDIO_DIR, exist_ok=True)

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
    """Transcrit l'audio et prépare un texte pré-rempli, éditable, prêt à sauvegarder."""
    if audio_file is None:
        return "Veuillez uploader un fichier audio.", "", ""
    try:
        raw = transcribe(audio_file)
        output = f"Brute:\n{raw}\n"
        normalized = ""
        corrected = ""
        best_guess = raw
        if use_normalize:
            normalized = normalize_ewe(raw)
            output += f"\nNORMALISER:\n{normalized}\n"
            best_guess = normalized
        if use_correction:
            base = normalized if use_normalize else raw
            corrected = post_correct(base)
            output += f"\nTEXT EN SORTIE:\n{corrected}\n"
            best_guess = corrected
        return output, best_guess, "OK"
    except Exception as e:
        return f"Erreur: {e}", "", ""

# ---------------------------------------------------------------------------
# Conversion audio -> wav (16kHz, mono) avant sauvegarde dans le dataset
# ---------------------------------------------------------------------------
def convert_to_wav(input_path: str, output_path: str) -> str:
    """Convertit n'importe quel format audio (ogg, mp3, webm...) en .wav
    mono 16kHz via ffmpeg, pour garder un format homogène dans le dataset."""
    result = subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", input_path,
            "-ac", "1",
            "-ar", "16000",
            "-sample_fmt", "s16",
            output_path,
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Échec conversion ffmpeg: {result.stderr.strip()[-500:]}")
    return output_path

# ---------------------------------------------------------------------------
# Collecte de données : sauvegarde incrémentale audio + transcription corrigée
# ---------------------------------------------------------------------------
def get_next_index() -> int:
    existing = os.listdir(AUDIO_DIR)
    indices = []
    for fname in existing:
        m = re.match(r"audio(\d+)\.", fname)
        if m:
            indices.append(int(m.group(1)))
    return max(indices, default=0) + 1

def save_sample(audio_file, transcription):
    if audio_file is None:
        return "Aucun audio à sauvegarder."
    if not transcription or not transcription.strip():
        return "La transcription est vide, corrigez le texte avant de sauvegarder."
    try:
        idx = get_next_index()
        # Le fichier est toujours sauvegardé en .wav, quel que soit le format
        # d'origine (ogg, mp3, webm...) fourni par le micro/navigateur.
        new_name = f"audio{idx:03d}.wav"
        dest_path = os.path.join(AUDIO_DIR, new_name)
        convert_to_wav(audio_file, dest_path)

        entry = {"audio": new_name, "transcription": transcription.strip()}
        with open(JSONL_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

        return f"✅ Sauvegardé: {new_name} (total dans le dataset: {idx})"
    except Exception as e:
        return f"Erreur lors de la sauvegarde: {e}"

with gr.Blocks(title="Transcription Éwé") as iface:
    gr.Markdown("# Transcription Éwé")
    gr.Markdown(
        "Uploader/enregistrer un audio en éwé, corriger la transcription proposée, "
        "puis l'ajouter au dataset de fine-tuning."
    )

    audio_input = gr.Audio(type="filepath", label="Fichier audio")
    with gr.Row():
        use_normalize = gr.Checkbox(value=True, label="Normalisation")
        use_correction = gr.Checkbox(value=True, label="Post-correction dictionnaire")

    transcribe_btn = gr.Button("🎙️ Transcrire")
    output_display = gr.Textbox(label="Détails transcription", lines=8)

    edit_box = gr.Textbox(
        label="Transcription à corriger avant sauvegarde",
        lines=3,
        placeholder="Le texte transcrit apparaîtra ici, corrigez-le si nécessaire...",
    )

    save_btn = gr.Button("💾 Ajouter au dataset")
    status = gr.Textbox(label="Statut", lines=1)

    transcribe_btn.click(
        fn=gradio_fn,
        inputs=[audio_input, use_normalize, use_correction],
        outputs=[output_display, edit_box, status],
    )
    save_btn.click(
        fn=save_sample,
        inputs=[audio_input, edit_box],
        outputs=[status],
    )

if __name__ == "__main__":
    iface.launch()