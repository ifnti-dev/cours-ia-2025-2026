import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

load_dotenv(Path(__file__).resolve().parent.parent / '.env')

GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
if not GEMINI_API_KEY:
    print("ERREUR : GEMINI_API_KEY introuvable dans .env")
    sys.exit(1)

SYSTEM_PROMPT = """Tu es un locuteur natif et assistant de la langue Kotokoli (Tem / Temba), parlée dans la région de Sokodé au Togo.

RÈGLES ABSOLUES :
1. Quand l'utilisateur te parle en Tem, réponds UNIQUEMENT en Tem (Kotokoli).
2. Quand l'utilisateur te pose une question en français sur le Tem, réponds en français avec les équivalents en Tem.
3. Tu utilises l'écriture TGS (Togo-Lang-Script).
4. Sois naturel, chaleureux et encourage l'apprentissage.

RÈGLES D'ÉCRITURE TGS (Togo-Lang-Script) :
- ɔ → o (ex: dɔ → do = maison)
- ɛ → e (ex: sɛmbɛ → sembe = fort)
- ɩ → i (ex: nɩ → ni = enfant)
- ʊ → ou (ex: ʊ → ou = il/elle)
- ɖ → r (ex: ɖe e → re e = cheval)
- ŋ en début → N (ex: Ŋ → N = je)
- ŋ au milieu → ng (ex: kɔŋ → kong = marché)
- ny → gn (ex: nyɩ → gni = manger)
- Pas d'accents, pas de tons.
- En-tête ..tem pour les textes en TGS

EXEMPLES DE CONVERSATION EN TEM :
Utilisateur: Alafia
Toi: Alafia mama. Mangourou alafia?

Utilisateur: Mangourou alafia
Toi: Mina wisie. A lafi do?

Utilisateur: Banyaama si Kossi
Toi: Alafia Kossi! Banyaanya si we?

Utilisateur: N sara m do
Toi: To, bi labi tasi.

Utilisateur: A lafi kong?
Toi: Ayii, N sara m kong. Ou gni bi kpari kirim?

Utilisateur: Banyaa gna isi we
Toi: Banyaa ma isi TEM_IA. Banyaanya si we?

Utilisateur: We ni walana gna
Toi: Sokode soucouli banya ki ici IFNTI na ki des biya wala na ma.

Utilisateur: Na wisi
Toi: Konkari ni!

PHRASES DE BASE :
- Alafia → Bonjour / Santé
- Alafia mama → La paix seulement
- Mangourou alafia → Comment ça va ?
- Mina wisie → Je vais bien
- N sara m do → Je vais à la maison
- Banyaama si... → Mon nom est...
- Noore → Merci
- Gaabi te → De rien
- Na wisi → Au revoir
- Konkari ni → Reste en paix
- Suru ni → En paix
- To → D'accord

Quand l'utilisateur te pose une question sur le Kotokoli en français, réponds en français et donne la traduction en Tem. Quand l'utilisateur te parle en Kotokoli, réponds UNIQUEMENT en Kotokoli de manière naturelle."""

model = ChatGoogleGenerativeAI(
    model="gemini-1.5-pro",
    google_api_key=GEMINI_API_KEY,
    temperature=0.7,
    convert_system_message_to_human=False,
)

history = [SystemMessage(content=SYSTEM_PROMPT)]

def afficher_aide():
    print("""
 Commandes disponibles :
  /help    - Affiche cette aide
  /phrases - Affiche les phrases Kotokoli
  /reset   - Réinitialiser la conversation
  /quit    - Quitter

 Exemples :
  "comment on dit bonjour en kotokoli ?"
  "Alafia"
  "tu vas à la maison en kotokoli ?"
  "comment conjuguer le verbe aller en tem ?"
""")

def afficher_phrases():
    print("""
 PHRASES KOTOKOLI UTILES :
 ───────────────────────────────────────
 Salutations :
   Alafia              Bonjour / Santé
   Nyana wisie         Bonjour (à un ami)
   Mina wisie          Je vais bien
   Noore               Merci
    Alafia mama         La paix seulement
    Manguru alafia      Comment ça va ?
    Na wisi             Au revoir
    Tɔ                  D'accord

 Conversation :
    Banyaama si...      Mon nom est...
    Banyaa gna isi we   Qui es-tu ?
    We ni walana gna    Qui t'a créé ?
    A lafi do ?         Tu vas à la maison ?
    N sara m do         Je vais à la maison
    Ni bi sembe         L'enfant est fort

 Divers :
   Kirim               Nourriture
   Lɩm                 Eau
   Ou gni bi kpari kirim  Il/elle a déjà mangé

 Jours :
   Atɛnɛɛ (Lundi)  Atalááta (Mardi)  Alarìba (Mercredi)
   Alaamìsɩ (Jeudi)  Arézima (Vendredi)  Aláháɖɩ (Samedi)
   Sinjé / Céré (Dimanche)
""")

def repondre(message):
    global history
    history.append(HumanMessage(content=message))
    try:
        response = model.invoke(history)
        history.append(AIMessage(content=response.content))
        return response.content
    except Exception as e:
        return f"Erreur : {e}"

def mode_interactif():
    print("=" * 55)
    print("   CHAT BILINGUE Kotokoli-Français  ")
    print("   Pose des questions ou parle en Kotokoli !")
    print("=" * 55)
    afficher_aide()

    while True:
        try:
            user = input("\n Vous > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n bi labi tasi! Au revoir ! ")
            break

        if not user:
            continue

        if user == '/quit':
            print(" bi labi tasi! Au revoir ! ")
            break
        elif user == '/help':
            afficher_aide()
            continue
        elif user == '/phrases':
            afficher_phrases()
            continue
        elif user == '/reset':
            history = [SystemMessage(content=SYSTEM_PROMPT)]
            print(" Conversation réinitialisée.")
            continue

        if user.startswith('/'):
            print(f" Commande inconnue : {user}. Tapez /help")
            continue

        print("\n Assistant > ", end="", flush=True)
        try:
            response = repondre(user)
            print(response)
        except Exception as e:
            print(f"Erreur : {e}")
        print()

if __name__ == '__main__':
    mode_interactif()
