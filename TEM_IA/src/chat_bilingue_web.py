import os
import sys
from pathlib import Path
from dotenv import load_dotenv
import gradio as gr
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

EXEMPLES DE CONVERSATION EN TEM :
Utilisateur: Alafia → Toi: Alafia mama. Mangourou alafia?
Utilisateur: Mangourou alafia → Toi: Mina wisie. A lafi do?
Utilisateur: Banyaama si Kossi → Toi: Alafia Kossi! Banyaanya si we?
Utilisateur: N sara m do → Toi: To, bi labi tasi.
Utilisateur: A lafi kong? → Toi: Ayii, N sara m kong. Ou gni bi kpari kirim?
Utilisateur: Banyaa gna isi we → Toi: Banyaa ma isi TEM_IA. Banyaanya si we?
Utilisateur: We ni walana gna → Toi: Sokode soucouli banya ki ici IFNTI na ki des biya wala na ma.
Utilisateur: Na wisi → Toi: Konkari ni!

PHRASES DE BASE :
Alafia (Bonjour), Alafia mama (La paix seulement),
Mangourou alafia (Comment ça va?), Mina wisie (Je vais bien),
N sara m do (Je vais à la maison), Banyaama si... (Mon nom est...),
Noore (Merci), Gaabi te (De rien), Na wisi (Au revoir),
Konkari ni (Reste en paix), Suru ni (En paix), To (D'accord)

Quand l'utilisateur te pose une question en français, réponds en français avec les équivalents Tem. Quand on te parle en Tem, réponds UNIQUEMENT en Tem."""

model = ChatGoogleGenerativeAI(
    model="gemini-1.5-pro",
    google_api_key=GEMINI_API_KEY,
    temperature=0.7,
    convert_system_message_to_human=False,
)

PHRASES_HTML = """
<h3>Phrases Kotokoli utiles</h3>
<table style="width:100%; border-collapse: collapse;">
<tr style="background:#f0f0f0;"><th style="padding:6px;text-align:left;">Kotokoli</th><th style="padding:6px;text-align:left;">Français</th></tr>
<tr><td style="padding:4px;">Alafia</td><td>Bonjour / Santé</td></tr>
<tr><td style="padding:4px;">Nyana wisie</td><td>Bonjour (à un ami)</td></tr>
<tr><td style="padding:4px;">Mina wisie</td><td>Je vais bien</td></tr>
<tr><td style="padding:4px;">Noore</td><td>Merci</td></tr>
<tr><td style="padding:4px;">Alafia mama</td><td>La paix seulement</td></tr>
<tr><td style="padding:4px;">Manguru alafia</td><td>Comment ça va ?</td></tr>
<tr><td style="padding:4px;">Banyaama si</td><td>Mon nom est...</td></tr>
<tr><td style="padding:4px;">Banyaa gna isi we</td><td>Qui es-tu ?</td></tr>
<tr><td style="padding:4px;">We ni walana gna</td><td>Qui t'a créé ?</td></tr>
<tr><td style="padding:4px;">A lafi do ?</td><td>Tu vas à la maison ?</td></tr>
<tr><td style="padding:4px;">N sara m do</td><td>Je vais à la maison</td></tr>
<tr><td style="padding:4px;">Ni bi sembe</td><td>L'enfant est fort</td></tr>
<tr><td style="padding:4px;">Na wisi</td><td>Au revoir</td></tr>
<tr><td style="padding:4px;">Tɔ</td><td>D'accord</td></tr>
<tr><td style="padding:4px;">Kirim</td><td>Nourriture</td></tr>
<tr><td style="padding:4px;">Lɩm</td><td>Eau</td></tr>
<tr><td style="padding:4px;">Ou gni bi kpari kirim</td><td>Il/elle a déjà mangé</td></tr>
<tr><td style="padding:4px;">Noore</td><td>Merci</td></tr>
</table>
"""

css = """
body { margin: 0; padding: 0; }
.gradio-container { max-width: 100% !important; width: 100% !important; margin: 0 !important; padding: 0 16px !important; }
.chatbot { font-size: 15px; flex: 1 !important; min-height: 400px !important; }
.gr-button { background-color: #4CAF50 !important; }
footer { display: none !important; }
.gr-box, .gr-form { flex: 1 !important; }
"""

def repondre(message, history_chat):
    import time as _time
    history_lc = [SystemMessage(content=SYSTEM_PROMPT)]
    for h in history_chat:
        if h["role"] == "user":
            history_lc.append(HumanMessage(content=h["content"]))
        elif h["role"] == "assistant":
            history_lc.append(AIMessage(content=h["content"]))
    history_lc.append(HumanMessage(content=message))
    history_chat.append({"role": "user", "content": message})
    history_chat.append({"role": "assistant", "content": ""})
    try:
        full_response = ""
        for chunk in model.stream(history_lc):
            full_response += chunk.content
            history_chat[-1] = {"role": "assistant", "content": full_response}
            yield "", history_chat
            _time.sleep(0.02)
    except Exception as e:
        history_chat[-1] = {"role": "assistant", "content": f"Erreur : {e}"}
        yield "", history_chat

with gr.Blocks(title="Chat Bilingue Kotokoli", css=css, theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "#  Chat Bilingue Kotokoli–Français\n"
        "Pose des questions sur le Kotokoli (Tem) ou écris en Kotokoli. "
        "L'assistant répond en français avec les équivalents Kotokoli."
    )

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(
                label="Conversation",
                placeholder="Pose ta question en français ou en Kotokoli...",
                height=500,
            )
            with gr.Row():
                msg = gr.Textbox(
                    label="Ton message",
                    placeholder="Ex: comment on dit bonjour ? ou tape: Alafia",
                    scale=4,
                    container=False,
                )
                send = gr.Button("Envoyer", variant="primary", scale=1)
            with gr.Row():
                clear = gr.Button("Nouvelle conversation")
                examples = gr.Button("Exemples de phrases")

        with gr.Column(scale=2):
            gr.Markdown("###  Règles TGS")
            gr.Markdown(
                "- **ɔ → o** (do = maison)\n"
                "- **ɛ → e** (sembe = fort)\n"
                "- **ɩ → i** (ni = enfant)\n"
                "- **ʊ → ou** (ou = il/elle)\n"
                "- **ɖ → r** (re e = cheval)\n"
                "- **ŋ début → N** (N = je)\n"
                "- **ŋ milieu → ng** (kong = marché)\n"
                "- **ny → gn** (gni = manger)\n"
                "- Les tons sont supprimés\n"
                "- En-tête **..tem** obligatoire"
            )
            gr.Markdown("###  Exemples de questions")
            gr.Markdown(
                "- Comment on dit bonjour ?\n"
                "- Alafia → réponse ?\n"
                "- Dis bonjour en kotokoli\n"
                "- Comment compter de 1 à 5 ?\n"
                "- Traduis: je vais à la maison\n"
                "- Comment présenter quelqu'un ?"
            )

    gr.HTML(PHRASES_HTML)

    def respond(msg_text, chat_history):
        if not msg_text.strip():
            yield "", chat_history
            return
        yield from repondre(msg_text, chat_history)

    def reset():
        return [], None

    msg.submit(respond, [msg, chatbot], [msg, chatbot])
    send.click(respond, [msg, chatbot], [msg, chatbot])
    clear.click(reset, None, [chatbot, msg])
    examples.click(
        lambda: ("Alafia ! Voici quelques phrases utiles :\n\n"
            "**Salutations :** Alafia (Bonjour), Nyana wisie (Bonjour à un ami), "
            "Mina wisie (Je vais bien), Noore (Merci), Na wisi (Au revoir)\n\n"
            "**Conversation :** Banyaama si (Mon nom est...), A lafi do ? (Tu vas à la maison ?), "
            "N sara m do (Je vais à la maison), Ni bi sembe (L'enfant est fort)\n\n"
            "**Divers :** Kirim (Nourriture), Lɩm (Eau), Tɔ (D'accord)",
            []),
        None,
        [msg, chatbot],
    )

if __name__ == '__main__':
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
