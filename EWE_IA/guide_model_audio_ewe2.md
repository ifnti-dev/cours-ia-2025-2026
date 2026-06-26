# Guide détaillé — model_audio_ewe2.ipynb

Ce notebook implémente un pipeline complet de **reconnaissance vocale pour l'éwé** en utilisant le modèle Whisper fine-tuné `abiyo27/whisper-small-ewe-2`.

---

## Étape 1 — Installation des dépendances

```python
%pip install -q transformers torch torchaudio jiwer gradio noisereduce soundfile librosa
```

**Pourquoi c'est important :** Ce sont toutes les bibliothèques nécessaires pour :
- `transformers` — charger et exécuter le modèle Whisper
- `torch` / `torchaudio` — manipulation des tenseurs et de l'audio
- `jiwer` — calcul des métriques WER/CER (qualité de transcription)
- `gradio` — interface utilisateur interactive
- `noisereduce` — réduction du bruit audio
- `soundfile` / `librosa` — lecture et traitement des fichiers audio

Sans ces dépendances, aucune étape du pipeline ne peut fonctionner.

---

## Étape 2 — Installation de FFmpeg

```python
!apt-get update -qq && apt-get install -y -qq ffmpeg
```

**Pourquoi c'est important :** FFmpeg est le couteau suisse de l'audio. Il permet de :
- Convertir n'importe quel format audio (mp3, m4a, ogg, wav, etc.) en WAV 16kHz
- Normaliser le canal (stéréo → mono)
- Rééchantillonner à la fréquence exigée par Whisper (16000 Hz)

Sans FFmpeg, le notebook ne pourrait traiter que des fichiers déjà au bon format, ce qui est rarement le cas en pratique.

---

## Étape 3 — Imports et détection du device

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```

**Pourquoi c'est important :** Whisper est un modèle volumineux (244M paramètres pour `whisper-small`). Sur GPU, une transcription prend 1-2 secondes ; sur CPU, elle peut prendre 30 secondes à plusieurs minutes. La détection automatique du device évite à l'utilisateur d'avoir à le configurer manuellement.

---

## Étape 4 — Chargement du dictionnaire éwé pour post-correction

Fichiers sources : `searchs/ewe_dict.jsonl` et `searchs/ewe_dataset.csv`

```python
ewe_lexicon = load_ewe_dict()    # 656 mots éwé avec définitions
ewe_corrections = load_ewe_dataset()
```

**Pourquoi c'est important :** Whisper peut faire des erreurs de transcription (surtout sur une langue peu représentée comme l'éwé). Le dictionnaire permet de :
1. **Vérifier** si chaque mot transcrit existe réellement en éwé
2. **Corriger** les mots mal orthographiés en les rapprochant des entrées connues (via similarité textuelle `SequenceMatcher`)
3. **Fournir une définition française** du mot transcrit

C'est une forme de **post-correction linguistique** qui comble les lacunes du modèle brut.

---

## Étape 5 — Normalisation intelligente de l'éwé

```python
def normalize_ewe_advanced(text, preserve_tones=True):
```

**Pourquoi c'est important :** L'éwé utilise des caractères spéciaux (`ɖ`, `ɛ`, `ɔ`, `ŋ`, `Ɛ`, `Ɔ`) et des marques tonales (`¹`, `Ø`, `Ý`, `Ú`). Ces caractères posent problème :
- **Unicode** : un même caractère peut exister sous forme composée ou décomposée → `unicodedata.normalize("NFD")` uniformise
- **Tons** : ils sont essentiels pour le sens en éwé (un mot peut changer de sens selon le ton), mais Whisper ne les produit pas toujours
- **Caractères spéciaux** : la normalisation remplace `ɖ→d`, `ɛ→e`, `ɔ→o`, `ŋ→n` pour obtenir un texte standardisé

La fonction préserve les tons en les extrayant avant nettoyage et en les ajoutant comme annotation `[...]`.

**Importance :** Sans cette normalisation, la comparaison entre transcription et référence (pour les métriques) serait faussée par des différences purement orthographiques.

---

## Étape 6 — Post-correction via dictionnaire

```python
def post_correct_with_lexicon(text, lexicon, corrections):
```

**Pourquoi c'est important :** Cette fonction applique une correction linguistique en trois niveaux :
1. **Correspondance exacte** — le mot existe dans le dictionnaire → on le garde
2. **Correspondance floue** — si le mot n'existe pas, on cherche le mot du dictionnaire le plus proche (similarité > 85%) → on le remplace
3. **Aucune correspondance** — on garde le mot original (peut être un nom propre ou un mot hors dictionnaire)

**Importance :** C'est le mécanisme principal d'amélioration de la qualité. Sans cette étape, les erreurs de Whisper restent telles quelles.

---

## Étape 7 — Prétraitement audio avancé

Trois fonctions qui transforment l'audio brut avant transcription :

### 7a — `reduce_noise()`
Utilise `noisereduce` pour atténuer le bruit de fond (vent, souffle, environnement).
**Importance :** Whisper est sensible au bruit. Un audio bruité produit des transcriptions dégradées.

### 7b — `normalize_volume()`
Ajuste le volume à un niveau cible (-20 dBFS).
**Importance :** Les enregistrements ont des volumes très variables. Un volume trop faible donne des transcriptions vides, trop fort peut saturer.

### 7c — `trim_silence()`
Supprime le silence en début et fin d'enregistrement via `librosa.effects.trim`.
**Importance :** Les silences inutiles allongent le temps de traitement et peuvent déstabiliser le modèle.

### 7d — `preprocess_audio()` (pipeline complet)
Enchaîne : **conversion FFmpeg → trimming → réduction bruit → normalisation volume**.
**Pourquoi c'est important :** C'est l'étape qui standardise n'importe quel fichier audio (peu importe son format, sa qualité, son volume) en un signal propre et uniforme que Whisper peut traiter de manière optimale.

---

## Étape 8 — Chargement du modèle Whisper

```python
MODEL_ID = "abiyo27/whisper-small-ewe-2"
processor = WhisperProcessor.from_pretrained(MODEL_ID)
model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID).to(device)
```

**Pourquoi c'est important :** C'est le **cœur du système**. `abiyo27/whisper-small-ewe-2` est un modèle Whisper-small (244M paramètres) qui a été fine-tuné spécifiquement pour l'éwé sur le dataset `BibleTTS_Ewe-Bible`. Sans ce modèle fine-tuné, Whisper standard ne saurait pas transcrire l'éwé correctement.

Note : on ne force pas la langue (`forced_decoder_ids = None`) car le modèle a déjà appris à transcrire en éwé pendant son fine-tuning.

---

## Étape 9 — Fonction de transcription complète

```python
def transcribe_audio(audio_path, use_post_correction=True, ...):
```

C'est la fonction **principale** qui orchestre tout le pipeline :
1. Prétraite l'audio (FFmpeg + bruit + volume + silence)
2. Charge l'audio via `torchaudio`
3. Convertit en mono + 16kHz si nécessaire
4. Extrait les `input_features` via le `processor` de Whisper
5. Génère la transcription avec `model.generate()`
6. Décode les token IDs en texte
7. Normalise le texte (optionnel)
8. Post-corrige via dictionnaire (optionnel)
9. Retourne un dictionnaire complet (brute, normalisée, corrigée)

**Importance :** C'est l'étape qui **intègre toutes les précédentes** en un seul appel. L'utilisateur peut ainsi transcrire un fichier audio sans se soucier des détails techniques.

---

## Étape 10 — Métriques d'évaluation (WER / CER)

```python
def compute_metrics(reference, hypothesis):
    return {"wer": ..., "cer": ...}
```

- **WER** (Word Error Rate) : pourcentage de mots mal transcrits
- **CER** (Character Error Rate) : pourcentage de caractères mal transcrits

**Pourquoi c'est important :** Sans métriques, on ne peut pas mesurer objectivement la qualité du modèle. Ces chiffres permettent de :
- Comparer différents modèles entre eux
- Détecter une régression après un changement
- Quantifier l'amélioration apportée par la post-correction

---

## Étape 11 — Traitement par lots

```python
def batch_transcribe(audio_dir="audio", extensions=(".wav",".mp3",...)):
```

**Pourquoi c'est important :** Permet de transcrire **tous les fichiers d'un dossier d'un coup**. Utile pour :
- Traiter un corpus complet sans intervention manuelle
- Évaluer le modèle sur plusieurs échantillons
- Automatiser le traitement

Sans cette fonction, il faudrait appeler `transcribe_audio()` manuellement pour chaque fichier.

---

## Étape 12 — Interface Gradio

```python
def launch_gradio():
    iface = gr.Interface(...)
    iface.launch(share=True)
```

**Pourquoi c'est important :** Gradio crée une **interface web interactive** accessible :
- Localement (http://127.0.0.1:7860)
- Publiquement (via `share=True`, lien HTTPS temporaire)

L'utilisateur peut uploader un fichier audio, cocher/décocher des options et voir le résultat immédiatement. **C'est le point d'entrée utilisateur final du projet.**

---

## Étape 13 — Test avec les fichiers audio locaux

```python
results = batch_transcribe("audio", use_post_correction=True)
```

**Pourquoi c'est important :** Vérifie immédiatement que tout le pipeline fonctionne sur les fichiers de démonstration présents dans le dossier `audio/`. Permet un **test de bout en bout** sans avoir à chercher des fichiers audio externes.

---

## Étape 14 — Évaluation avec référence (optionnelle)

Cellule commentée qui montre comment **comparer** une transcription à une référence connue.

**Pourquoi c'est important :** Quand on dispose d'une transcription de référence (parole éwé enregistrée avec son texte exact), on peut calculer le WER/CER pour mesurer objectivement la qualité du modèle.

---

## Étape 15 — Upload manuel (Colab uniquement)

Cellule commentée pour uploader un fichier depuis l'ordinateur local vers Colab via `google.colab.files.upload()`.

**Pourquoi c'est important :** Sur Colab, on n'a pas accès aux fichiers locaux par défaut. Cette fonctionnalité permet d'importer facilement des fichiers audio à transcrire.

---

## Résumé du flux global

```
Fichier audio (quelconque)
       │
       ▼
┌─────────────────────────────────┐
│  FFmpeg : mono + 16kHz + WAV   │  ← Étape 7d
├─────────────────────────────────┤
│  Trim silence + Réduction bruit │  ← Étapes 7a, 7c
├─────────────────────────────────┤
│  Normalisation volume           │  ← Étape 7b
└─────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────┐
│  WhisperProcessor : features    │  ← Étape 8
├─────────────────────────────────┤
│  model.generate() → token IDs   │  ← Étape 9
├─────────────────────────────────┤
│  batch_decode() → texte brut    │
└─────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────┐
│  Normalisation éwé              │  ← Étape 5
├─────────────────────────────────┤
│  Post-correction dictionnaire   │  ← Étape 6
└─────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────┐
│  Résultat final (texte éwé)     │
└─────────────────────────────────┘
```
