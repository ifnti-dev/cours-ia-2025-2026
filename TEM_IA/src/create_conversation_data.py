"""
Crée un dataset de dialogues Tem (Kotokoli) pour l'entraînement conversationnel.
Format: ..tem
User: <message>
Assistant: <reponse>
"""
import json, random
from pathlib import Path

random.seed(42)

# Paires de dialogue Tem (TGS) : (message_utilisateur, reponse_assistant)
DIALOGUES = [
    # ── Salutations ──
    ("Alafia", "Alafia mama"),
    ("Alafia", "Mangourou alafia"),
    ("Alafia", "Alafia mamam"),
    ("Mangourou alafia", "Mina wisie"),
    ("Mangourou alafia", "Alafia mama"),
    ("Alafia mama", "Mangourou alafia"),
    ("Alafia mama", "Alafia"),
    ("Nyana wisi", "Mina wisie"),
    ("Nyana wisi", "Alafia"),
    ("Nyaavini kazo", "Alafia"),
    ("Nyaavini kazo", "Bavini kazo"),
    ("Nyaavini kazo", "Mangourou alafia"),
    ("Mi vini kazo", "Alafia mamam"),
    ("Nyana nyandii", "Mana mandi"),
    ("Noore", "Gaabi te"),
    ("Mi noore", "Gaabi te"),
    ("Nyana buwa", "Alafia mama"),
    ("Nyana fo", "Alafia"),
    ("Mangourou alafia", "Mangourou alafia"),
    ("Wangourou alafia", "Mina wisie"),
    ("Nyangourou alafia", "Alafia mama"),
    ("Bangourou alafia", "Alafia mamam"),
    ("Dangourou alafia", "Alafia"),
    ("Nyana ki yakou", "Alafia mama"),
    # ── Présentations ──
    ("Banyaama si", "Banyaanya si we?"),
    ("Banyaama si Araphat", "Alafia Araphat! A lafi do?"),
    ("Banyaama si Adama", "Alafia Adama! I we Ghana?"),
    ("Banyaama si Azizi", "Alafia Azizi! Banyaanya si we?"),
    ("Banyaa gna isi we", "Banyaa ma isi TEM_IA"),
    ("Banyaa gna isi we", "Banyaa ma isi TEM_IA. Banyaanya si we?"),
    ("We ni walana gna", "Sokode soucouli banya ki ici IFNTI na ki de biya wala na ma"),
    ("Soucouli kim we ni ge ki de kouboni","Banyaa ki de koubini isi Sabirou TEOURI"),
    ("Banyaanya si we?", "Banyaama si Kossi"),
    ("Banyaanya si we?", "Banyaama si Araphat"),
    ("Banyaanya si we?", "Banyaama si Essoh"),
    ("Leban ge mi ngee", "Banyaanya si we?"),
    ("Me ngee Sokode bu", "Alafia! Me ngee Sokode bu ma"),
    ("Me ngee togo ni", "Alafia! Me ngee togo ni ma"),
    ("Me nwe na alou", "Banyaanya si we?"),
    ("Nye nwe na alou", "Alafia! Me nwe na alou ma"),
    # ── Questions / Réponses ──
    ("A lafi do?", "N sara m do"),
    ("A lafi do?", "Ayii, N sara m do"),
    ("A lafi kong?", "N sara m kong"),
    ("A lafi Sokode?", "N sara m Sokode"),
    ("N sara m do", "To, a lafi do"),
    ("N sara m kong", "To, ou sara m kong"),
    ("Ou gni bi kpari kirim?", "Ayii, N gni bi kpari kirim"),
    ("Ou gni bi kpari kirim?", "Ayii, kirim sembe"),
    ("Ou gni bi kpari kirim?", "Han, ma gni bi kpari"),
    ("Kirim", "Ou gni bi kpari kirim?"),
    ("Lim", "Ou gni bi kpari lim?"),
    # ── Famille ──
    ("Caawou we we?", "Caawou ke Bafilo bu"),
    ("Kowou we we?", "Kowou ke Sokode bu"),
    ("Newou we we?", "Newou ke sukuli biya"),
    ("Me vei na Ka", "Alafia! Ou we Sokode?"),
    ("Moronri ke Bafilo bu", "Alafia! Me ngee Bafilo bu ma"),
    # ── Au revoir ──
    ("Na wisi", "Konkari ni"),
    ("Na wisi", "Suru ni"),
    ("Na wisi", "Bi labi tasi"),
    ("Bi labi tasi", "To, konkari ni"),
    ("Bi la cere", "To, bi la cere"),
    ("Bi jo ingini", "To, suru ni"),
    ("Konkari ni", "Na wisi"),
    ("Suru ni", "Konkari ni"),
    # ── Phrases narratives / Divers ──
    ("Ni bi sembe", "To, ni bi sembe"),
    ("Ni bi kpakpa", "Ayii, ni bi kpakpa"),
    ("Foore we?", "Ayii, foore we"),
    ("Foore we?", "Han, foore han we"),
    ("Liidee we", "To, liidee we"),
    ("To", "Alafia"),
    ("To", "Mangourou alafia"),
]

# Générer des dialogues multi-tours (enchaînement de paires)
def generer_multitour(seed_pairs, max_tours=3):
    dialogues = []
    for _ in range(200):
        n_tours = random.randint(1, max_tours)
        dialogue = []
        for _ in range(n_tours):
            pair = random.choice(seed_pairs)
            dialogue.append(pair)
        if len(dialogue) >= 1:
            dialogues.append(dialogue)
    return dialogues

def formater_dialogue(dialogue_pairs):
    lignes = ["..tem"]
    for user_msg, asst_msg in dialogue_pairs:
        lignes.append(f"User: {user_msg}")
        lignes.append(f"Assistant: {asst_msg}")
    return "\n".join(lignes)

def formater_tour_unique(pair):
    user_msg, asst_msg = pair
    return f"..tem\nUser: {user_msg}\nAssistant: {asst_msg}"

# Création du dataset
dataset = []

# 1. Dialogues à un tour
for pair in DIALOGUES:
    dataset.append({"text": formater_tour_unique(pair), "type": "single", "source": "manuel"})

# 2. Dialogues multi-tours
multi = generer_multitour(DIALOGUES, max_tours=4)
for dial in multi:
    dataset.append({"text": formater_dialogue(dial), "type": "multi", "source": "genere"})

# 3. Variations par permutation (inverser certains rôles pour plus de diversité)
for pair in DIALOGUES:
    # Parfois l'utilisateur peut dire la réponse et l'assistant la salutation
    if random.random() < 0.3:
        dataset.append({"text": formater_tour_unique((pair[1], pair[0])), "type": "single_inverse", "source": "genere"})

# 4. Conversations plus longues à partir du corpus narratif
NARRATIFS = [
    "Naana waana naani.",
    "A re e eeberi.",
    "Coo moo ol.",
    "Liide dl b ye.",
    "Aboon te bedee tom.",
    "Too, boe bile, boe bile.",
]
for narr in NARRATIFS:
    dataset.append({"text": f"..tem\nUser: {narr}\nAssistant: Alafia mama", "type": "narratif", "source": "manuel"})

random.shuffle(dataset)

# Sauvegarder
output_dir = Path(__file__).resolve().parent.parent / 'kotokoli_model_final'
with open(output_dir / 'conversations_tgs.jsonl', 'w', encoding='utf-8') as f:
    for item in dataset:
        f.write(json.dumps(item, ensure_ascii=False) + '\n')

print(f" Dataset de conversations créé : {len(dataset)} dialogues")
print(f" Exemples :")
for item in dataset[:5]:
    print(f"\n{'='*40}")
    print(item['text'][:150])
