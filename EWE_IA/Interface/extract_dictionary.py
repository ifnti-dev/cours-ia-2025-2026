#!/usr/bin/env python3
"""
Extraction du dictionnaire éwé-français depuis ewe_raw.txt.

Approche : découper le texte à chaque occurrence de MOT_ÉWÉ + POS,
où qu'elle apparaisse (début ou milieu de ligne). Cela gère la mise
en page 2 colonnes du livre original.
"""

import re
import json
import csv
import os

RAW_PATH = "searchs/ewe_raw.txt"
JSONL_OUT = "searchs/ewe_dict.jsonl"
CSV_OUT = "searchs/ewe_dataset.csv"
SOURCE = "Dictionnaire éwé-français, Jacques Rongier, L'Harmattan 2015"

# POS tags (triés par longueur décroissante)
POS_TAGS = [
    "loc.conj", "loc.adv", "pr.pers", "n+num",
    "sn", "sv", "n", "v", "adv", "conj", "np",
    "intrj", "num", "det", "part", "id",
    "pl", "dial", "abrév", "gramm", "nég", "nm",
    "poss", "postp", "pr", "prép", "prog", "prov",
    "refl", "rel", "tr", "intr", "ind", "int",
    "pers", "fig", "foc", "fut",
]
POS_PATTERN = "|".join(re.escape(t) for t in sorted(POS_TAGS, key=len, reverse=True))

EWE_CHARS = r"a-zA-ZÉ¹ØÝÚ×Þˆˇˉˊˋ̃ɖɛɔŋɳɣʋʃʒɲƉƊƐƆÂâîôûêëïüÿæøåñ'\-"

# Mots français à exclure
FRENCH_STOP = {
    'a', 'au', 'aux', 'ce', 'ces', 'cet', 'cette',
    'dans', 'de', 'des', 'du', 'en', 'est', 'et',
    'ils', 'la', 'le', 'les', 'leur', 'lui', 'mais',
    'me', 'mes', 'mon', 'ne', 'nos', 'notre', 'nous',
    'on', 'par', 'pas', 'pour', 'que', 'qui', 'sa',
    'se', 'ses', 'si', 'son', 'sur', 'ta', 'te',
    'tes', 'toi', 'ton', 'tu', 'un', 'une', 'vos',
    'votre', 'vous', 'ont', 'sont', 'font', 'fait',
    'avec', 'tout', 'tous', 'toute', 'toutes',
    'plus', 'moins', 'tres', 'peu', 'assez', 'comme',
    'quand', 'ou', 'donc', 'car', 'ni', 'sous',
    'chez', 'vers', 'pendant', 'depuis', 'avant',
    'apres', 'entre', 'contre', 'malgre', 'selon',
    'sans', 'encore', 'aussi', 'ainsi', 'enfin',
    'alors', 'puis', 'cependant', 'pourtant', 'certes',
    'bref', 'sept', 'huit', 'neuf', 'dix', 'cinq',
    'quatre', 'trois', 'deux', 'six', 'meme', 'autre',
    'tel', 'telle', 'aucun', 'nul', 'certain', 'chaque',
    'quelque', 'plusieurs', 'autant', 'tant', 'combien',
    'presque', 'environ', 'sitot', 'peut', 'avoir',
    'etre', 'faire', 'dire', 'aller', 'voir', 'savoir',
    'pouvoir', 'vouloir', 'valoir', 'falloir',
    'quiconque', 'quelconque', 'aujourdhui', 'demain',
    'hier', 'maintenant', 'alors', 'toujours', 'jamais',
    'souvent', 'parfois', 'rarement', 'partout',
    'ailleurs', 'aucunement', 'nullement', 'plutot',
    'plutôt', 'voici', 'voila', 'jusque', 'desormais',
    'neanmoins', 'toutefois', 'nonobstant', 'or',
    'donc', 'quoique', 'bienque', 'lorsque', 'puisque',
}

# Noms propres éwé connus
EWE_NAMES = {
    'Aba', 'Abla', 'Ablewa', 'Ablewo', 'Abra', 'Afi',
    'Afua', 'Ama', 'Amo', 'Aku', 'Akua', 'Awusi',
    'Aza', 'Esi', 'Kofi', 'Koku', 'Mawu', 'Seny',
    'Yaw', 'Yawo', 'Yawa', 'Adele', 'Agbey',
    'Adz', 'Kpodz', 'Gbek',
}


def is_valid_ewe_word(word):
    if len(word) < 2:
        return False
    word_lower = word.lower()
    if word_lower in FRENCH_STOP:
        return False
    if word[0].isupper() and word not in EWE_NAMES and word.isalpha():
        if word_lower not in ('aba',):
            return False
    return True


def main():
    if not os.path.exists(RAW_PATH):
        print(f"ERREUR : {RAW_PATH} introuvable")
        return

    with open(RAW_PATH, 'r', encoding='utf-8') as f:
        raw_text = f.read()

    # Nettoyage préliminaire : enlever les sauts de ligne pour obtenir
    # le texte comme un flux continu, puis insérer un marqueur à chaque
    # début de ligne pour faciliter le repérage des entrées.
    lines = raw_text.split('\n')

    # Filtrer les lignes de bruit
    clean_lines = []
    for l in lines:
        s = l.strip()
        if not s:
            continue
        if re.match(r"^\s*\d+\s*$", s):  # numéro de page
            continue
        if re.match(r"^Dictionnaire", s, re.IGNORECASE):
            continue
        if re.match(r"^ABREÑVIATIONS", s, re.IGNORECASE):
            continue
        if re.match(r"^[A-ZÉ]\s*$", s):  # lettre section
            continue
        if re.match(r"^(Achev|N I L|Dépôt légal|sur les presses)", s, re.IGNORECASE):
            continue
        clean_lines.append(s)

    text = '\n'.join(clean_lines)

    # Ignorer l'introduction : le dictionnaire commence à "a- pref¹ixe nominal"
    intro_end = text.find("a- pref¹ixe nominal")
    if intro_end >= 0:
        text = text[intro_end:]
    else:
        # Fallback : chercher la première occurrence du pattern entrée
        pass

    # Pattern pour trouver TOUTES les entrées, n'importe où dans le texte
    # On utilise un lookbehind pour s'assurer que l'entrée est précédée
    # d'un espace ou d'un début de ligne (pas d'une lettre)
    SPLIT_RE = re.compile(
        r"(?<!\w)"                               # pas précédé d'une lettre
        r"([" + EWE_CHARS + r"]{2,})"            # mot éwé
        r"\s*"
        r"(?:\([^)]+\)\s*)?"                     # composant optionnel
        r"(?:" + POS_PATTERN + r")"              # POS tag
        r"\s+",
        re.DOTALL
    )

    # Trouver tous les matchs
    matches = list(SPLIT_RE.finditer(text))
    print(f"Occurrences de motifs entrée trouvées : {len(matches)}")

    if not matches:
        print("Aucune entrée trouvée !")
        return

    # Découper le texte en segments : chaque match est le début d'une entrée
    # Le segment [i] va de la fin du match [i-1] au début du match [i]
    entries_raw = []

    for i, m in enumerate(matches):
        word = m.group(1)
        # Vérifier la validité du mot
        if not is_valid_ewe_word(word):
            continue

        # Déterminer le POS tag
        pos = None
        match_end = m.end()
        match_text = m.group(0)
        for p in sorted(POS_TAGS, key=len, reverse=True):
            if re.search(re.escape(p) + r"\s", match_text):
                pos = p
                break
        if not pos:
            continue

        # Définition : texte après ce match jusqu'au début du prochain
        if i + 1 < len(matches):
            next_start = matches[i + 1].start()
            def_text = text[match_end:next_start]
        else:
            def_text = text[match_end:]

        # Nettoyer la définition
        def_text = re.sub(r'\s+', ' ', def_text).strip()
        # Enlever les "entrées" résiduelles qui auraient pu rester dans la définition
        # (cas où le split n'a pas fonctionné)
        # Limiter à 500 caractères max pour la définition
        if len(def_text) > 500:
            def_text = def_text[:500]

        # Ignorer les définitions trop courtes (< 3 car.) ou vides
        if len(def_text) < 3:
            continue

        entries_raw.append((word, pos, def_text))

    print(f"Entrées valides après filtrage : {len(entries_raw)}")

    # Assembler les entrées
    # Dédoublonnage : même mot + même POS = garder la définition la plus longue
    entries_dict = {}
    for word, pos, def_text in entries_raw:
        key = (word.lower(), pos)
        if key not in entries_dict or len(def_text) > len(entries_dict[key][1]):
            entries_dict[key] = (word, pos, def_text)

    # Filtrer agressivement les entrées invalides
    def is_valid_entry(word, pos, def_text):
        if len(word) < 2 or len(def_text) < 3:
            return False

        if not re.search(r'[aeiouyAEIOUYÉ¹ØÝÚ]', word):
            return False

        if word[0].isdigit():
            return False

        # Suffixes français typiques
        french_suffixes = (
            'tion', 'sio', 'tio', 'tat', 'eur', 'oire', 'esse',
            'ence', 'ance', 'euse', 'teur', 'trice', 'sion',
            'xion', 'ment', 'sant', 'tude', 'age', 'isme',
            'iste', 'tion', 'sph', 'omb', 'ptio',
        )
        for suf in french_suffixes:
            if word.lower().endswith(suf):
                return False

        # Mots français ou OCR garbage
        french_words = {
            'absolutio', 'acromio', 'actio', 'allocatio', 'associatio',
            'atio', 'attentio', 'cautio', 'chausso', 'cicatrisatio',
            'colonisatio', 'compensatio', 'compet¹itio', 'compe¹titio',
            'concessio', 'constructio', 'consultatio', 'conversatio',
            'convictio', 'dec¹isio', 'del¹eg¹atio', 'del¹iber¹atio',
            'desquamatio', 'destabilisatio', 'destructio', 'de¹cisio',
            'de¹portatio', 'discussio', 'divinatio', 'europe¹e',
            'excitatio', 'exemptio', 'exe¹cutio', 'exportatio',
            'e¹le¹vatio', 'e¹vacuatio', 'fabricatio', 'fondatio',
            'fornicatio', 'fortificatio', 'hanneto', 'he¹sitatio',
            'importatio', 'installatio', 'inversio', 'loi',
            'male¹dictio', 'manifestatio', 'obtentio', 'occasio',
            'oppositio', 'perceptio', 'plantatio', 'populatio',
            'positio', 'pre¹paratio', 'proclamatio', 'professio',
            'propositio', 'provocatio', 'purificatio', 'ratio',
            'respiratio', 'sessio', 'sio', 'solutio', 'spoliatio',
            'statio', 'suffocatio', 'talo', 'teÚte', 'tio', 'to',
            'tourbillo', 'trai', 'traditionnel', 'trempli',
            'ua', 'udza', 'uiÉ', 'ume', 'unnu¹',
            'unyal', 'utinu', 'ut¹inuny', 'uwo', 'va', 'vacci',
            'vaccinatio', 'vanneri',
        }
        if word.lower() in french_words:
            return False

        # Mots français communs
        common_french = {
            'les', 'une', 'des', 'ces', 'mes', 'tes', 'ses',
            'nos', 'vos', 'sur', 'dans', 'avec', 'pour', 'sans',
            'chez', 'mais', 'donc', 'car', 'puis', 'alors',
            'est', 'sont', 'ont', 'font', 'fait', 'peut',
            'vert', 'pte', 'eve', 'nat', 'tressent',
            'agbled', 'miÉef', 'miÉeåo', 'kplýw',
            'afin', 'chacu', 'nous', 'vous', 'ils', 'elles',
        }
        if word.lower() in common_french:
            return False

        return True

    # Nettoyage final des définitions
    entries = []
    for (word_lower, pos), (word, pos2, def_text) in sorted(entries_dict.items()):
        # Tronquer la définition au premier pattern suspect
        # qui ressemblerait à une nouvelle entrée non capturée
        clean_def = def_text

        if not is_valid_entry(word, pos, clean_def):
            continue

        entries.append({
            'mot_ewe': word,
            'categorie': pos,
            'definition_fr': clean_def,
            'source': SOURCE
        })

    print(f"Entrées finales (dédoublonnées) : {len(entries)}")

    # Afficher échantillon
    print(f"\nÉchantillon ({min(30, len(entries))} premières entrées) :")
    for e in entries[:30]:
        def_preview = e['definition_fr'][:100]
        print(f"  [{e['categorie']:8s}] {e['mot_ewe'][:25]:25s} → {def_preview}")

    # Vérifier les entrées suspectes
    suspects = [e for e in entries if len(e['definition_fr']) < 10]
    if suspects:
        print(f"\nEntrées suspectes (déf. < 10 car.) : {len(suspects)}")
        for e in suspects[:10]:
            print(f"  [{e['categorie']}] {e['mot_ewe']} → '{e['definition_fr'][:60]}'")

    # Écrire JSONL
    with open(JSONL_OUT, 'w', encoding='utf-8') as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + '\n')
    print(f"\nJSONL : {JSONL_OUT} ({len(entries)} entrées)")

    # Générer CSV
    csv_entries = []
    for e in entries:
        csv_entries.append({
            'ewe_word': e['mot_ewe'],
            'definition': e['definition_fr'],
            'instruction': f"Que signifie le mot Ewe '{e['mot_ewe']}' ?",
            'response': f"En Ewe, '{e['mot_ewe']}' ({e['categorie']}) signifie : {e['definition_fr']}"
        })

    with open(CSV_OUT, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['ewe_word', 'definition', 'instruction', 'response'])
        writer.writeheader()
        writer.writerows(csv_entries)
    print(f"CSV : {CSV_OUT} ({len(csv_entries)} entrées)")

    # Stats
    pos_counts = {}
    for e in entries:
        cat = e['categorie'] or 'inconnu'
        pos_counts[cat] = pos_counts.get(cat, 0) + 1
    print("\nCatégories grammaticales :")
    for cat, count in sorted(pos_counts.items(), key=lambda x: -x[1]):
        print(f"  {cat}: {count}")


if __name__ == '__main__':
    main()
