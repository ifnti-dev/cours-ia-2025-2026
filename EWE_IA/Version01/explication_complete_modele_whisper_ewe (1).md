# Explication complète du modèle Whisper fine-tuné pour la transcription de l’éwé

## 1. Introduction

Dans ce projet, nous utilisons un modèle de reconnaissance vocale automatique (ASR : Automatic Speech Recognition) capable de transformer un fichier audio contenant de la parole en texte.

Le modèle utilisé est :

- `abiyo27/whisper-small-ewe-2`

Ce modèle est basé sur Whisper, une architecture développée par urlOpenAIhttps://openai.com.

Le modèle a été entraîné (fine-tuné) pour reconnaître la langue éwé.

---

# 2. Qu’est-ce que Whisper ?

Whisper est un modèle d’intelligence artificielle spécialisé dans :

- la transcription audio,
- la reconnaissance vocale,
- la traduction,
- la détection de langue.

Whisper fonctionne avec un réseau de neurones profond appelé Transformer.

Le modèle apprend à associer :

- des signaux audio,
- avec des séquences de texte.

Exemple :

Audio :

```text
Bonjour comment allez-vous
```

Le modèle produit :

```text
Bonjour comment allez-vous
```

---

# 3. Architecture générale de Whisper

Whisper est composé de deux grandes parties :

## 3.1 Encodeur (Encoder)

L’encodeur :

- reçoit le signal audio,
- extrait les caractéristiques importantes,
- transforme l’audio en représentation numérique.

L’audio est converti en spectrogramme Mel.

Le spectrogramme représente :

- les fréquences,
- l’énergie,
- l’évolution du son dans le temps.

Le modèle travaille donc sur des nombres et non directement sur l’audio brut.

---

## 3.2 Décodeur (Decoder)

Le décodeur reçoit les représentations créées par l’encodeur.

Son rôle est de générer le texte mot par mot.

Exemple :

Le modèle peut générer :

```text
Bonjour
```

puis :

```text
Bonjour comment
```

puis :

```text
Bonjour comment allez-vous
```

jusqu’à la phrase complète.

---

# 4. Pourquoi utiliser Whisper Small ?

Whisper existe en plusieurs tailles :

| Modèle | Taille | Rapidité | Précision |
|---|---|---|---|
| tiny | très petit | très rapide | faible |
| base | petit | rapide | moyenne |
| small | moyen | bon compromis | bonne |
| medium | grand | plus lent | très bonne |
| large | très grand | lent | excellente |

Le modèle utilisé ici est :

```text
whisper-small
```

Avantages :

- bonne précision,
- taille raisonnable,
- compatible GPU Colab,
- suffisamment puissant pour fine-tuning.

---

# 5. Qu’est-ce qu’un fine-tuning ?

Le fine-tuning consiste à :

- prendre un modèle déjà entraîné,
- puis le réentraîner sur une tâche spécifique.

Ici :

- Whisper connaît déjà beaucoup de langues,
- mais l’éwé n’est pas bien supporté.

Le créateur du modèle a donc :

1. pris Whisper Small,
2. ajouté des données audio en éwé,
3. continué l’entraînement.

Résultat :

le modèle devient spécialisé pour la langue éwé.

---

# 6. Données d’entraînement

Pour entraîner un modèle ASR, il faut :

## 6.1 Les audios

Exemple :

```text
audio_001.wav
```

Contient une phrase parlée.

---

## 6.2 Les transcriptions

Exemple :

```text
Miawoe zɔ
```

Le modèle apprend alors la relation :

```text
audio -> texte
```

---

# 7. Pipeline complet de transcription

Le système suit plusieurs étapes.

---

# 8. Étape 1 : Upload du fichier audio

Code :

```python
from google.colab import files

uploaded = files.upload()
audio_original = list(uploaded.keys())[0]
```

Explication :

- `files.upload()` ouvre une fenêtre,
- l’utilisateur choisit un fichier,
- le fichier est envoyé dans Colab.

Puis :

```python
audio_original = list(uploaded.keys())[0]
```

récupère automatiquement le nom du fichier.

---

# 9. Étape 2 : Conversion audio avec ffmpeg

Code :

```python
subprocess.run([
    "ffmpeg",
    "-i", audio_original,
    "-ac", "1",
    "-ar", "16000",
    "-sample_fmt", "s16",
    audio_converti,
    "-y"
])
```

---

## Pourquoi convertir l’audio ?

Les modèles Whisper attendent :

- un audio mono,
- fréquence 16 kHz,
- format PCM.

---

## Signification des paramètres

### `-ac 1`

Convertit en mono.

Une seule piste audio.

---

### `-ar 16000`

Convertit la fréquence à 16000 Hz.

Whisper a été entraîné avec cette fréquence.

---

### `-sample_fmt s16`

Convertit les données audio en PCM 16 bits.

Format standard pour les modèles ASR.

---

# 10. Étape 3 : Chargement du modèle

Code :

```python
processor = WhisperProcessor.from_pretrained(model_id)
```

Le processor :

- prépare les données,
- convertit l’audio,
- gère le tokenizer.

---

Puis :

```python
model = WhisperForConditionalGeneration.from_pretrained(model_id)
```

charge le réseau de neurones.

---

# 11. Le tokenizer

Le tokenizer transforme le texte en nombres.

Exemple :

```text
Bonjour
```

peut devenir :

```text
[125, 82, 456]
```

Les réseaux de neurones manipulent des nombres.

---

# 12. Pourquoi l’erreur `<|ewe|>` ?

Tu as obtenu :

```python
ValueError: Le token <|ewe|> n'est pas dans le vocabulaire
```

Cela signifie que le tokenizer ne contient pas ce token.

Whisper connaît officiellement certaines langues :

- anglais,
- français,
- espagnol,
- etc.

Mais l’éwé n’existe pas officiellement dans Whisper.

Le fine-tuning apprend donc la langue sans forcément ajouter un token spécial.

C’est pourquoi il ne faut pas forcer :

```python
<|ewe|>
```

---

# 13. Étape 4 : Chargement audio avec torchaudio

Code :

```python
waveform, sample_rate = torchaudio.load(audio_converti)
```

Résultat :

- `waveform` contient les données audio,
- `sample_rate` contient la fréquence.

---

# 14. Resampling

Code :

```python
resampler = torchaudio.transforms.Resample(
    orig_freq=sample_rate,
    new_freq=16000
)
```

Le resampling adapte la fréquence si nécessaire.

---

# 15. Étape 5 : Préparation des features

Code :

```python
inputs = processor(
    audio_array,
    sampling_rate=16000,
    return_tensors="pt"
)
```

Le processor :

- normalise l’audio,
- crée les spectrogrammes Mel,
- prépare les tenseurs PyTorch.

---

# 16. Qu’est-ce qu’un tenseur ?

Un tenseur est une structure mathématique utilisée par PyTorch.

Exemple :

- scalaire,
- vecteur,
- matrice,
- tableau multidimensionnel.

Les modèles Deep Learning utilisent des tenseurs.

---

# 17. Passage GPU

Code :

```python
input_features = inputs.input_features.to(device)
```

Si un GPU est disponible :

```python
device = "cuda"
```

Sinon :

```python
device = "cpu"
```

Le GPU accélère énormément les calculs.

---

# 18. Étape 6 : Génération du texte

Code :

```python
predicted_ids = model.generate(
    input_features,
    task="transcribe"
)
```

Le modèle :

1. analyse l’audio,
2. prédit les tokens,
3. génère la transcription.

---

# 19. Étape 7 : Décodage

Code :

```python
transcription = processor.batch_decode(
    predicted_ids,
    skip_special_tokens=True
)[0]
```

Le décodage transforme :

```text
[15, 48, 92]
```

vers :

```text
phrase finale
```

---

# 20. Pourquoi utiliser `torch.no_grad()` ?

Code :

```python
with torch.no_grad():
```

Cela désactive le calcul des gradients.

Avantages :

- moins de mémoire,
- plus rapide,
- utile en inférence.

---

# 21. Différence entre entraînement et inférence

## Entraînement

Le modèle apprend.

Il modifie ses poids.

---

## Inférence

Le modèle utilise ce qu’il a appris.

Il ne modifie plus ses poids.

La transcription est une inférence.

---

# 22. Les poids du modèle

Les poids représentent les connaissances apprises.

Pendant l’entraînement :

- les poids changent,
- le modèle devient meilleur.

Un modèle Whisper peut contenir des millions de paramètres.

---

# 23. Pourquoi Whisper fonctionne bien ?

Whisper est puissant car :

- énorme dataset,
- architecture Transformer,
- entraînement massif,
- robustesse au bruit,
- multilingue.

---

# 24. Limites du modèle

Même fine-tuné, le modèle peut avoir des difficultés :

- accents différents,
- bruit important,
- mauvaise qualité micro,
- chevauchement de voix,
- dialectes rares.

---

# 25. Améliorations possibles

On peut améliorer le système avec :

- plus de données éwé,
- nettoyage audio,
- suppression du bruit,
- augmentation de données,
- modèles plus grands.

---

# 26. Résumé global du pipeline

Le pipeline complet est :

```text
Audio
   ↓
Conversion ffmpeg
   ↓
Chargement torchaudio
   ↓
Processor Whisper
   ↓
Spectrogrammes Mel
   ↓
Encodeur Transformer
   ↓
Décodeur Transformer
   ↓
Tokens prédits
   ↓
Décodage texte
   ↓
Transcription finale
```

---

# 27. Normalisation des caractères éwé

Après avoir obtenu une transcription fonctionnelle, un nouveau problème apparaît.

Les langues africaines utilisent souvent :

- des accents,
- des diacritiques,
- des caractères Unicode spéciaux.

Exemples en éwé :

```text
ɖ ɛ ɔ ŋ
```

Ces caractères peuvent poser plusieurs problèmes :

- augmentation du vocabulaire,
- multiplication des tokens rares,
- difficulté du tokenizer,
- erreurs de transcription,
- mauvais apprentissage.

---

# 28. Pourquoi supprimer les accents et signes spéciaux ?

L’objectif est de simplifier la langue pour le modèle.

Exemple :

```text
ɖéka ŋutsu wɔ
```

peut devenir :

```text
deka nutsu wo
```

Le modèle apprend alors plus facilement.

---

# 29. Avantages de la normalisation

La normalisation permet :

- un vocabulaire plus petit,
- moins de caractères rares,
- une meilleure généralisation,
- moins d’erreurs ASR,
- un tokenizer plus stable,
- un entraînement plus efficace.

Cette approche est très utilisée pour les langues africaines peu dotées.

---

# 30. Le problème Unicode

Certains caractères ne sont pas de simples lettres accentuées.

Exemple :

```text
ɖ
```

Ce caractère est une vraie lettre Unicode spéciale.

Donc une simple suppression des accents ne suffit pas.

---

# 31. Suppression des accents Unicode

Code :

```python
import unicodedata


def remove_accents(text):

    text = unicodedata.normalize('NFD', text)

    text = ''.join(
        c for c in text
        if unicodedata.category(c) != 'Mn'
    )

    return text
```

---

## Explication détaillée

### `unicodedata.normalize('NFD', text)`

Décompose les caractères accentués.

Exemple :

```text
é
```

peut devenir :

```text
e + accent
```

---

### `unicodedata.category(c)`

Retourne la catégorie Unicode du caractère.

---

### `Mn`

`Mn` signifie :

```text
Mark Nonspacing
```

Ce sont les accents.

Le code supprime donc tous les accents.

---

# 32. Limite de cette approche

Le problème :

```python
remove_accents("ɖ")
```

retourne encore :

```text
ɖ
```

car ce n’est pas un accent.

C’est un caractère spécial.

---

# 33. Mapping manuel des caractères éwé

Il faut donc créer un dictionnaire de remplacement.

Code :

```python
mapping = {
    "ɖ": "d",
    "ɛ": "e",
    "ɔ": "o",
    "ŋ": "n"
}
```

---

# 34. Fonction complète de normalisation

Code :

```python
import unicodedata


def normalize_ewe(text):

    # Décomposition Unicode
    text = unicodedata.normalize('NFD', text)

    # Suppression accents
    text = ''.join(
        c for c in text
        if unicodedata.category(c) != 'Mn'
    )

    # Mapping manuel
    mapping = {
        "ɖ": "d",
        "ɛ": "e",
        "ɔ": "o",
        "ŋ": "n"
    }

    for k, v in mapping.items():
        text = text.replace(k, v)

    return text.lower()
```

---

# 35. Exemple de normalisation

Code :

```python
texte = "ɖéka ŋutsu wɔ"

print(normalize_ewe(texte))
```

Résultat :

```text
deka nutsu wo
```

---

# 36. Intégration dans le pipeline Whisper

Le pipeline devient maintenant :

```text
Audio
   ↓
Whisper transcription
   ↓
Texte brut éwé
   ↓
Normalisation Unicode
   ↓
Suppression accents
   ↓
Remplacement caractères spéciaux
   ↓
Texte final simplifié
```

---

# 37. Nouveau code complet avec normalisation

```python
import torch
import torchaudio
import subprocess
import unicodedata

from google.colab import files
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration
)

# =========================================================
# 1. Fonction de normalisation
# =========================================================


def normalize_ewe(text):

    # Décomposition Unicode
    text = unicodedata.normalize('NFD', text)

    # Suppression accents
    text = ''.join(
        c for c in text
        if unicodedata.category(c) != 'Mn'
    )

    # Mapping manuel caractères éwé
    mapping = {
        "ɖ": "d",
        "ɛ": "e",
        "ɔ": "o",
        "ŋ": "n"
    }

    for k, v in mapping.items():
        text = text.replace(k, v)

    return text.lower()


# =========================================================
# 2. Configuration modèle
# =========================================================

model_id = "abiyo27/whisper-small-ewe-2"

# GPU ou CPU

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device :", device)

# =========================================================
# 3. Chargement du processor
# =========================================================

processor = WhisperProcessor.from_pretrained(model_id)

# =========================================================
# 4. Chargement du modèle
# =========================================================

model = WhisperForConditionalGeneration.from_pretrained(
    model_id
).to(device)

# =========================================================
# 5. Upload du fichier audio
# =========================================================

uploaded = files.upload()

audio_original = list(uploaded.keys())[0]

print("Audio reçu :", audio_original)

# =========================================================
# 6. Conversion audio avec ffmpeg
# =========================================================

audio_converti = "/content/audio_clean.wav"

subprocess.run([
    "ffmpeg",
    "-i", audio_original,
    "-ac", "1",
    "-ar", "16000",
    "-sample_fmt", "s16",
    audio_converti,
    "-y"
])

print("Conversion terminée")

# =========================================================
# 7. Chargement audio
# =========================================================

waveform, sample_rate = torchaudio.load(audio_converti)

# Mono
if waveform.shape[0] > 1:
    waveform = waveform.mean(dim=0, keepdim=True)

# Resampling si nécessaire
if sample_rate != 16000:

    resampler = torchaudio.transforms.Resample(
        orig_freq=sample_rate,
        new_freq=16000
    )

    waveform = resampler(waveform)

# Conversion numpy

audio_array = waveform.squeeze().numpy()

print("Audio prêt")

# =========================================================
# 8. Extraction des features
# =========================================================

inputs = processor(
    audio_array,
    sampling_rate=16000,
    return_tensors="pt"
)

input_features = inputs.input_features.to(device)

# =========================================================
# 9. Génération transcription
# =========================================================

with torch.no_grad():

    predicted_ids = model.generate(
        input_features,
        task="transcribe"
    )

# =========================================================
# 10. Décodage
# =========================================================

transcription = processor.batch_decode(
    predicted_ids,
    skip_special_tokens=True
)[0]

# =========================================================
# 11. Normalisation finale
# =========================================================

transcription_normalisee = normalize_ewe(transcription)

# =========================================================
# 12. Affichage
# =========================================================

print("
========================")
print("TRANSCRIPTION BRUTE")
print("========================
")

print(transcription)

print("
========================")
print("TRANSCRIPTION NORMALISÉE")
print("========================
")

print(transcription_normalisee)
```

---

# 38. Pourquoi normaliser aussi pendant l’entraînement ?

Si le modèle est entraîné sur des textes simplifiés :

```text
deka nutsu wo
```

mais qu’en test il reçoit :

```text
ɖéka ŋutsu wɔ
```

alors il peut produire de mauvaises prédictions.

La règle importante est donc :

```text
Même normalisation à l'entraînement et en inférence
```

---

# 39. Réentraînement futur du modèle

Le prochain objectif peut être :

1. récupérer un corpus éwé,
2. normaliser tous les textes,
3. créer un dataset propre,
4. fine-tuner Whisper,
5. comparer les performances.

---

# 40. Utilisation du repository Togo-Lang-Script

Le repository GitHub suivant :

```text
https://github.com/Essoh21/Togo-Lang-Script
```

peut aider à :

- translittérer les textes,
- normaliser les langues togolaises,
- simplifier les caractères,
- générer un corpus propre.

---

# 41. Résumé global du nouveau pipeline

```text
Audio
   ↓
Conversion ffmpeg
   ↓
Whisper
   ↓
Transcription brute
   ↓
Suppression accents
   ↓
Remplacement caractères spéciaux
   ↓
Texte normalisé
   ↓
Résultat final
```

---

# 42. Conclusion

Le projet repose maintenant sur deux parties importantes :

1. la reconnaissance vocale avec Whisper,
2. la normalisation linguistique de l’éwé.

Cette approche permet :

- un modèle plus robuste,
- moins d’erreurs,
- une meilleure généralisation,
- un vocabulaire simplifié,
- un futur entraînement plus efficace.

Le système complet combine :

- Deep Learning,
- Transformers,
- traitement audio,
- Unicode,
- normalisation linguistique,
- reconnaissance vocale automatique.

