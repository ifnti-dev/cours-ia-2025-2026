# Transcription Audio Éwé — Whisper Fine-tuné

Reconnaissance vocale automatique pour la langue **éwé** à partir d'un modèle Whisper fine-tuné.

Le modèle de base est [`abiyo27/whisper-small-ewe-2`](https://huggingface.co/abiyo27/whisper-small-ewe-2), lui-même fine-tuné de `openai/whisper-small` sur le dataset [`abiyo27/BibleTTS_Ewe-Bible`](https://huggingface.co/datasets/abiyo27/BibleTTS_Ewe-Bible).

## Arborescence

```
Projet_IA_EWE/
├── app.py                              # Interface Gradio locale
├── extract_dictionary.py               # Extraction du dictionnaire éwé-français
├── finetune_whisper_ewe.ipynb          # Fine-tuning Whisper (Colab)
├── model_audi_ewe.ipynb                # Notebook d'inférence (v1)
├── model_audio_ewe2.ipynb              # Notebook d'inférence (v2, amélioré)
├── audio/                              # Exemples audios éwé
│   ├── audio_ewe6.wav
│   ├── audio_ewe7.wav
│   ├── audio_ewe8.wav
│   └── audio_ewe9.wav
├── searchs/                            # Dictionnaire éwé-français
│   ├── ewe_dict.jsonl                  # 656 entrées structurées
│   ├── ewe_dataset.csv                 # Dataset pour post-correction
│   ├── ewe_raw.txt                     # Source OCR brute
│   ├── dictionnaire_ewe1.pdf
│   └── dictionnaire_ewe2.pdf
├── explication_complete_modele_whisper_ewe (1).md  # Documentation pédagogique
└── README.md
```

## Prérequis

- Python 3.10+
- GPU recommandé pour l'inférence (CUDA) ; obligatoire pour l'entraînement
- Compte Google (pour Colab, fine-tuning uniquement)

## Option A — Fine-tuning sur Colab (entraînement)

1. Ouvrir [`finetune_whisper_ewe.ipynb`](finetune_whisper_ewe.ipynb) dans Google Colab
2. Runtime → Run all
3. Autoriser le montage de Google Drive (le modèle y sera sauvegardé)
4. Après ~35 min (4000 steps), télécharger `whisper-ewe-finetuned.zip` depuis Google Drive

## Option B — Utilisation locale (inférence seule)

### 1. Installer les dépendances

```bash
pip install gradio transformers torch torchaudio librosa soundfile accelerate evaluate jiwer
```

### 2. Récupérer le modèle

**Option B1 : modèle pré-entraîné (sans fine-tuning supplémentaire)**

```python
from transformers import pipeline
pipe = pipeline("automatic-speech-recognition", model="abiyo27/whisper-small-ewe-2")
result = pipe("audio_ewe6.wav")
print(result["text"])
```

**Option B2 : modèle fine-tuné (après Colab)**

1. Extraire `whisper-ewe-finetuned.zip` dans un dossier `whisper-ewe-finetuned/` à la racine du projet
2. Lancer l'interface Gradio :

```bash
python app.py
```

3. Ouvrir l'URL affichée (http://127.0.0.1:7860) et uploader un fichier audio éwé

### 3. Test avec les notebooks existants

Les notebooks [`model_audi_ewe.ipynb`](model_audi_ewe.ipynb) et [`model_audio_ewe2.ipynb`](model_audio_ewe2.ipynb) permettent de tester l'inférence directement dans Colab.

## Description des fichiers

| Fichier | Rôle |
|---|---|
| `finetune_whisper_ewe.ipynb` | Fine-tuning de `whisper-small-ewe-2` sur `BibleTTS_Ewe-Bible` (4000 steps, export .zip) |
| `app.py` | Interface Gradio locale : upload audio → transcription éwé (avec normalisation + post-correction dictionnaire) |
| `model_audio_ewe2.ipynb` | Inférence avec prétraitement audio avancé (réduction bruit, normalisation) et post-correction |
| `model_audi_ewe.ipynb` | Inférence simple, première version |
| `extract_dictionary.py` | Parse le fichier OCR `searchs/ewe_raw.txt` pour produire `searchs/ewe_dict.jsonl` et `searchs/ewe_dataset.csv` |
| `searchs/ewe_dict.jsonl` | 656 entrées dictionnaire (mot_ewe, catégorie, définition_fr) pour post-correction |
| `searchs/ewe_dataset.csv` | 656 lignes format instruction/réponse pour fine-tuning NLP |
| `searchs/ewe_raw.txt` | Source OCR brute du "Dictionnaire éwé-français" (Jacques Rongier, L'Harmattan 2015) |

## Dépendances principales

```
transformers>=4.41
torch>=2.0
torchaudio
datasets>=2.19
librosa
soundfile
gradio
accelerate
evaluate
jiwer
noisereduce
```

## Licence

- Modèle : [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)
- Dataset BibleTTS : [CC-BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- Dictionnaire éwé-français : Jacques Rongier, L'Harmattan 2015
