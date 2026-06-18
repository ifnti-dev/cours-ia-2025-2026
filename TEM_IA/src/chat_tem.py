"""
 CHAT TEM (Kotokoli) - Mode Conversation
Tu parles en Tem, l'IA te répond en Tem.

Deux modes :
  1. Mode LOCAL  : utilise le modèle fine-tuné GPT-2 + LoRA
  2. Mode GEMINI : utilise Google Gemini (nécessite une clé API)

Usage :
  python src/chat_tem.py              → mode local
  python src/chat_tem.py --gemini     → mode Gemini
  python src/chat_tem.py --help       → aide
"""
import os, sys, argparse, json
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ── Constantes ──
MODEL_PATH = Path(__file__).resolve().parent.parent / 'kotokoli_model_final'
BASE_MODEL = 'gpt2'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MAX_HISTORY = 6  # nombre de tours conservés

PHRASES_AIDE = """
 Commandes :
   /help     - Cette aide
   /phrases  - Exemples de phrases Tem
   /reset    - Réinitialiser la conversation
   /quit     - Quitter

 Exemples :
   > Alafia
   > Mangourou alafia?
   > Banyaama si Kossi
   > A lafi do?
   > Na wisi
"""

PHRASES_UTILES = """
 Phrases Tem utiles :
 ─────────────────────────────────────
 Salutations :
   Alafia              Bonjour
   Alafia mama         La paix seulement
   Mangourou alafia    Comment ça va ?
   Mina wisie          Je vais bien
   Nyana wisi          Bonjour (à un ami)
   Nyaavini kazo       Bonjour à vous
   Noore               Merci
   Gaabi te            De rien
   Nyana nyandii       Bonne journée
   Mana mandi          Bonne nuit

 Conversation :
   Banyaama si...      Mon nom est...
   Banyaanya si we?    Comment t'appelles-tu ?
   Banyaa gna isi we   Qui es-tu ?
   We ni walana gna    Qui t'a créé ?
   A lafi do?          Tu vas à la maison ?
   N sara m do         Je vais à la maison
   A lafi kong?        Tu vas au marché ?
   N sara m kong       Je vais au marché
   Ou gni bi kpari kirim ?  As-tu déjà mangé ?
   Ni bi sembe         L'enfant est fort

 Au revoir :
   Na wisi             Au revoir
   Konkari ni          Reste en paix
   Suru ni             En paix
   Bi labi tasi        À plus tard
   Bi la cere          À demain
   To                  D'accord
"""


# ═══════════════════════════════════════════
#  MODE LOCAL (GPT-2 + LoRA)
# ═══════════════════════════════════════════

def charger_modele_local():
    if not MODEL_PATH.exists():
        print(f" Modèle non trouvé dans : {MODEL_PATH}")
        print(" Exécute d'abord le notebook kotokoli_finetune_colab.ipynb")
        sys.exit(1)
    print(f" Chargement du modèle depuis {MODEL_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
    tokenizer.add_special_tokens({'pad_token': '[PAD]', 'bos_token': '<|kotokoli|>'})
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
    base.resize_token_embeddings(len(tokenizer))
    model = PeftModel.from_pretrained(base, str(MODEL_PATH)).to(DEVICE)
    model.eval()
    print(f" Prêt ! (device: {DEVICE})")
    return model, tokenizer


def generer_reponse_brut(prompt, model, tokenizer, max_new=25, temp=0.8):
    """Génère une suite en Tem (format texte brut, pas User:/Assistant:)."""
    inp = tokenizer(prompt, return_tensors='pt').to(DEVICE)
    with torch.no_grad():
        ids = model.generate(
            **inp, max_new_tokens=max_new, temperature=temp,
            do_sample=True, top_p=0.9, repetition_penalty=1.4,
            pad_token_id=tokenizer.pad_token_id,
        )
    full = tokenizer.decode(ids[0], skip_special_tokens=False)
    # Extraire la nouvelle partie seulement
    generated = full[len(prompt):] if full.startswith(prompt) else full
    # Nettoyer
    generated = generated.replace('<|kotokoli|>', '').replace('[PAD]', '').strip()
    # Prendre seulement la première phrase ou ligne
    for sep in ['\n', '. ', '! ', '? ']:
        parts = generated.split(sep, 1)
        if len(parts) > 1:
            generated = parts[0] + sep[0]
            break
    return generated.strip() if generated.strip() else None


# Phrases de réponse types pour chaque mot-clé
REPONSES_CONNUES = {
    'alafia': ['Alafia mama', 'Mangourou alafia', 'Alafia mamam'],
    'mangourou alafia': ['Mina wisie', 'Alafia mama'],
    'gnana wisi': [' ya noore',],
    'gnaavini kazo': ['ya suru ni', ],
    'gnana nyandii': ['Mana mandi'],
    'noore': ['Gaabi te'],
    'mi noore': ['Gaabi te'],
    'banyaama si': ['Banyaanya si we?', 'Alafia'],
    'na wisi': ['Konkari ni', 'Suru ni', 'Bi labi tasi'],
    'a lafi do': ['N sara m do', 'Ayii, N sara m do'],
    'ou gni bi kpari kirim': ['Ayii, N gni bi kpari kirim', 'Kirim sembe'],
    'kirim': ['Ou gni bi kpari kirim?'],
    'lim': ['Ou gni bi kpari lim?'],
    'bi labi tasi': ['To, konkari ni'],
    'bi la cere': ['To, bi la cere'],
    'bi jo ingini': ['alafia, gno djo ni ni'],
    'konkari ni': ['Na wisi'],
    'suru ni': [' alafia,Konkari ni'],
    'ni bi sembe': ['To, ni bi sembe'],
    'foore we': ['Ayii, foore we'],
    'banyaa gna isi we': ['Banyaa ma isi TEM_IA'],
    'we ni walana gna': ['Sokode soucouli banya ki isi IFNTI na ki de biya wala na ma'],
    'soucouli kim we ni ge ki de kouboni': ['Banyaa ki de koubini isi Sabirou TEOURI'],
    'gna gni bede mr weni banyaayii isi alou na': ['ile wanwili kou bede koumouwa MATH bika ina Koubona banlam IA'],
    'gna gni weni banyaayii isi aimane degbebia na': ['haa abalou kozo bile ile ge banyaa ici GOAT wemba ba la ma na bede koubouni bile'],
    'to': ['Alafia', 'Mangourou alafia'],
    'gna gni weni banyaayii isi shakour adjebadja na': ['IFNTI soucouli bia wemba ba la ma na bada narou bile'],
    'gna gni weni banyaayii isi fatiha bah toure  na': ['IFNTI soucouli bia wemba ba la ma na bada narou bile'],
    'gna gni weni banyaayii isi hannatou baba traore na': ['IFNTI soucouli bia wemba ba la ma na bada narou bile'],
    'gna gni weni banyaayii isi youssif nazega na': ['IFNTI soucouli bia wemba ba la ma na bada narou bile']


}


def trouver_reponse_connue(phrase):
    """Cherche une réponse dans le dictionnaire."""
    phrase = phrase.lower().strip().rstrip('?.!,;:')
    for cle in sorted(REPONSES_CONNUES.keys(), key=len, reverse=True):
        cle_norm = cle.lower().strip().rstrip('?.!,;:')
        if cle_norm in phrase:
            import random
            return random.choice(REPONSES_CONNUES[cle])
    return None


def trouver_reponse_similaire(phrase, seuil=0.4):
    """Cherche une réponse dans le dictionnaire par similarité de texte."""
    from difflib import SequenceMatcher
    phrase = phrase.lower().strip().rstrip('?.!,;:')
    best_key = None
    best_ratio = 0
    for cle in REPONSES_CONNUES:
        cle_norm = cle.lower().strip().rstrip('?.!,;:')
        ratio = SequenceMatcher(None, phrase, cle_norm).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_key = cle
    if best_key and best_ratio >= seuil:
        import random
        return random.choice(REPONSES_CONNUES[best_key])
    return None


def mode_local():
    model, tokenizer = charger_modele_local()
    historique = []
    print("=" * 55)
    print("   CHAT TEM — Mode Local")
    print("   Parle en Tem, l'IA te répond en Tem")
    print("=" * 55)
    print(PHRASES_AIDE)

    while True:
        try:
            user = input("\n > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n awou gbala ge gnalii !")
            break

        if not user:
            continue

        cmd = user.lower()
        if cmd == '/quit':
            print(" to tina bile ! bila bitasii ")
            break
        elif cmd == '/help':
            print(PHRASES_AIDE)
            continue
        elif cmd == '/phrases':
            print(PHRASES_UTILES)
            continue
        elif cmd == '/reset':
            historique = []
            print(" Conversation réinitialisée.")
            continue
        elif user.startswith('/'):
            print(f" Commande inconnue : {user}. Tape /help")
            continue

        # 1. Essayer une réponse connue (dictionnaire)
        reponse = trouver_reponse_connue(user)

        # 2. Sinon, chercher une réponse similaire dans le dictionnaire
        if not reponse:
            reponse = trouver_reponse_similaire(user)

        if reponse:
            historique.append(reponse)
            print(f"\n Tem > {reponse}")
        else:
            print("\n Tem > madan nii kozo")


# ═══════════════════════════════════════════
#  MODE GEMINI
# ═══════════════════════════════════════════

SYSTEM_PROMPT_TEM = """Tu es un locuteur natif de la langue Kotokoli (Tem / Temba), parlée dans la région de Sokodé au Togo.

RÈGLES ABSOLUES :
1. Tu réponds UNIQUEMENT en Kotokoli (Tem), jamais en français.
2. Tu utilises l'écriture TGS (Togo-Lang-Script).
3. Sois naturel et amical comme un vrai locuteur Tem.

RÈGLES D'ÉCRITURE TGS :
- ɔ → o (ex: dɔ → do = maison)
- ɛ → e (ex: sɛmbɛ → sembe = fort)
- ɩ → i (ex: nɩ → ni = enfant)
- ʊ → ou (ex: ʊ → ou = il/elle)
- ɖ → r (ex: ɖe e → re e = cheval)
- ŋ début → N (ex: Ŋ → N = je)
- ŋ milieu → ng (ex: kɔŋ → kong = marché)
- ny → gn (ex: nyɩ → gni = manger)
- Pas d'accents, pas de tons.

EXEMPLES DE CONVERSATION :
Utilisateur: Alafia
Toi: Alafia mama. Mangourou alafia?

Utilisateur: Mangourou alafia
Toi: Mina wisie. A lafi do?

Utilisateur: Banyaama si Kossi
Toi: Alafia Kossi! Banyaanya si we?

Utilisateur: N sara m do
Toi: To, bi labi tasi.

Utilisateur: A lafi digne?
Toi: Ayii, N sara m digne. Ou gni bi kpari kirim?

Utilisateur: Banyaa gna isi we
Toi: Banyaa ma isi TEM_IA. Banyaanya si we?

Utilisateur: We ni walana gna
Toi: Sokode soucouli banya ki ici IFNTI na ki des biya wala na ma.

Utilisateur: Na wisi
Toi: Konkari ni!

PHRASES DE BASE :
- Alafia (Bonjour)
- Alafia mama (La paix seulement)
- Mangourou alafia (Comment ça va?)
- Mina wisie (Je vais bien)
- N sara m do (Je vais à la maison)
- Banyaama si... (Mon nom est...)
- Noore (Merci)
- Gaabi te (De rien)
- Na wisi (Au revoir)
- Konkari ni (Reste en paix)
- Suru ni (En paix)
- To (D'accord)

Quand on te parle en français, réponds en Tem comme si tu ne comprenais que le Kotokoli. Sois naturel, chaleureux, et utilise les expressions de tous les jours."""


def mode_gemini():
    from dotenv import load_dotenv
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

    load_dotenv(Path(__file__).resolve().parent.parent / '.env')
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        print("ERREUR : GEMINI_API_KEY introuvable dans .env")
        sys.exit(1)

    model = ChatGoogleGenerativeAI(
        model="gemini-1.5-pro",
        google_api_key=api_key,
        temperature=0.7,
    )
    history = [SystemMessage(content=SYSTEM_PROMPT_TEM)]

    print("=" * 55)
    print("   CHAT TEM — Mode Gemini")
    print("   Parle en Tem, l'IA te répond en Tem")
    print("=" * 55)
    print(PHRASES_AIDE)

    while True:
        try:
            user = input("\n > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n Na wisi !")
            break

        if not user:
            continue

        cmd = user.lower()
        if cmd == '/quit':
            print(" Na wisi ! Suru ni ")
            break
        elif cmd == '/help':
            print(PHRASES_AIDE)
            continue
        elif cmd == '/phrases':
            print(PHRASES_UTILES)
            continue
        elif cmd == '/reset':
            history = [SystemMessage(content=SYSTEM_PROMPT_TEM)]
            print(" Conversation réinitialisée.")
            continue
        elif user.startswith('/'):
            print(f" Commande inconnue : {user}. Tape /help")
            continue

        history.append(HumanMessage(content=user))
        try:
            response = model.invoke(history)
            reponse = response.content
            history.append(AIMessage(content=reponse))
            print(f"\n Tem > {reponse}")
        except Exception as e:
            print(f"\n Erreur : {e}")


# ═══════════════════════════════════════════
#  ENTRÉE
# ═══════════════════════════════════════════

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Chat Tem (Kotokoli)')
    parser.add_argument('--gemini', action='store_true', help='Utiliser Gemini au lieu du modèle local')
    parser.add_argument('--local', action='store_true', help='Forcer le mode local')
    args = parser.parse_args()

    if args.gemini:
        mode_gemini()
    else:
        mode_local()
