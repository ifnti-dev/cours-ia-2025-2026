"""
 CHAT TEM WEB — Interface Gradio
Parle en Tem (Kotokoli), l'IA répond en Tem.

Usage :
  python src/chat_tem_web.py              → mode local (GPT-2 + LoRA)
  python src/chat_tem_web.py --gemini     → mode Gemini
"""
import os, sys, argparse
from pathlib import Path
import gradio as gr

# ── Mode Local ──
def charger_modele_local():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel

    MODEL_PATH = Path(__file__).resolve().parent.parent / 'kotokoli_model_final'
    BASE_MODEL = 'gpt2'
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    if not MODEL_PATH.exists():
        return None, None, "Modèle non trouvé"
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
    tokenizer.add_special_tokens({'pad_token': '[PAD]', 'bos_token': '<|kotokoli|>'})
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
    base.resize_token_embeddings(len(tokenizer))
    model = PeftModel.from_pretrained(base, str(MODEL_PATH)).to(DEVICE)
    model.eval()
    return model, tokenizer, "Prêt"

_model_local, _tokenizer_local, _statut_local = charger_modele_local()

def repondre_local(message, history_chat, temperature, max_tokens):
    import time as _time

    if _model_local is None:
        yield "Modèle non trouvé. Entraîne d'abord le modèle.", history_chat
        return

    historique = []
    for h in history_chat[-6:]:
        historique.append(f"User: {h['content']}")
        if h["role"] == "assistant":
            historique.append(f"Assistant: {h['content']}")

    historique.append(f"User: {message}")
    prompt = "..tem\n" + "\n".join(historique) + "\nAssistant:"

    import torch
    inp = _tokenizer_local(prompt, return_tensors='pt').to(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )
    with torch.no_grad():
        ids = _model_local.generate(
            **inp, max_new_tokens=max_tokens, temperature=temperature,
            do_sample=True, top_p=0.9, repetition_penalty=1.3,
            pad_token_id=_tokenizer_local.pad_token_id,
        )
    texte = _tokenizer_local.decode(ids[0], skip_special_tokens=False)
    if texte.startswith(prompt):
        texte = texte[len(prompt):]
    texte = texte.strip().split('\n')[0].strip()
    texte = texte.replace('<|kotokoli|>', '').replace('[PAD]', '').strip()
    response = texte if texte else "(...)"

    history_chat.append({"role": "user", "content": message})
    history_chat.append({"role": "assistant", "content": ""})
    current = ""
    for char in response:
        current += char
        history_chat[-1] = {"role": "assistant", "content": current}
        yield "", history_chat
        _time.sleep(0.04)


# ── Mode Gemini ──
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
Utilisateur: Alafia → Toi: Alafia mama. Mangourou alafia?
Utilisateur: Mangourou alafia → Toi: Mina wisie. A lafi do?
Utilisateur: Banyaama si Kossi → Toi: Alafia Kossi! Banyaanya si we?
Utilisateur: N sara m do → Toi: To, bi labi tasi.
Utilisateur: A lafi kong? → Toi: Ayii, N sara m kong. Ou gni bi kpari kirim?
Utilisateur: Banyaa gna isi we → Toi: Banyaa ma isi TEM_IA. Banyaanya si we?
Utilisateur: We ni walana gna → Toi: Sokode soucouli banya ki ici IFNTI na ki des biya wala na ma.
Utilisateur: Na wisi → Toi: Konkari ni!

PHRASES DE BASE : Alafia (Bonjour), Alafia mama (La paix seulement),
Mangourou alafia (Comment ça va?), Mina wisie (Je vais bien),
N sara m do (Je vais à la maison), Banyaama si... (Mon nom est...),
Noore (Merci), Gaabi te (De rien), Na wisi (Au revoir),
Konkari ni (Reste en paix), Suru ni (En paix), To (D'accord)

Quand on te parle en français, réponds en Tem comme si tu ne comprenais que le Kotokoli."""

def charger_gemini():
    from dotenv import load_dotenv
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.messages import SystemMessage
    load_dotenv(Path(__file__).resolve().parent.parent / '.env')
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        return None, "Clé API Gemini non trouvée"
    model = ChatGoogleGenerativeAI(model="gemini-1.5-pro", google_api_key=api_key, temperature=0.7)
    return model, "Prêt"

_gemini_model, _gemini_statut = charger_gemini()

def repondre_gemini(message, history_chat):
    import time as _time
    if _gemini_model is None:
        yield "Gemini non disponible. Vérifie ta clé API.", history_chat
        return
    from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
    history_lc = [SystemMessage(content=SYSTEM_PROMPT_TEM)]
    for h in history_chat:
        if h["role"] == "user":
            history_lc.append(HumanMessage(content=h["content"]))
        elif h["role"] == "assistant":
            history_lc.append(AIMessage(content=h["content"]))
    history_lc.append(HumanMessage(content=message))
    try:
        history_chat.append({"role": "user", "content": message})
        history_chat.append({"role": "assistant", "content": ""})
        full_response = ""
        for chunk in _gemini_model.stream(history_lc):
            full_response += chunk.content
            history_chat[-1] = {"role": "assistant", "content": full_response}
            yield "", history_chat
            _time.sleep(0.02)
    except Exception as e:
        history_chat[-1] = {"role": "assistant", "content": f"Erreur : {e}"}
        yield "", history_chat


# ── Interface ──
CSS = """
body { margin: 0; padding: 0; }
.gradio-container { max-width: 100% !important; width: 100% !important; margin: 0 !important; padding: 0 16px !important; }
.chatbot { font-size: 15px; flex: 1 !important; min-height: 400px !important; }
footer { display: none !important; }
"""

PHRASES_HTML = """
<h3> Phrases Tem utiles</h3>
<table style="width:100%; border-collapse: collapse;">
<tr style="background:#f0f0f0;"><th style="padding:6px;text-align:left;">Tem</th><th style="padding:6px;text-align:left;">Français</th></tr>
<tr><td style="padding:4px;">Alafia</td><td>Bonjour</td></tr>
<tr><td style="padding:4px;">Alafia mama</td><td>La paix seulement</td></tr>
<tr><td style="padding:4px;">Mangourou alafia</td><td>Comment ça va ?</td></tr>
<tr><td style="padding:4px;">Mina wisie</td><td>Je vais bien</td></tr>
<tr><td style="padding:4px;">Banyaama si...</td><td>Mon nom est...</td></tr>
<tr><td style="padding:4px;">Banyaa gna isi we</td><td>Qui es-tu ?</td></tr>
<tr><td style="padding:4px;">We ni walana gna</td><td>Qui t'a créé ?</td></tr>
<tr><td style="padding:4px;">A lafi do ?</td><td>Tu vas à la maison ?</td></tr>
<tr><td style="padding:4px;">N sara m do</td><td>Je vais à la maison</td></tr>
<tr><td style="padding:4px;">Na wisi</td><td>Au revoir</td></tr>
<tr><td style="padding:4px;">Noore</td><td>Merci</td></tr>
<tr><td style="padding:4px;">Gaabi te</td><td>De rien</td></tr>
<tr><td style="padding:4px;">To</td><td>D'accord</td></tr>
</table>
"""

def lancer(mode):
    with gr.Blocks(title=f"Chat Tem - Mode {'Gemini' if mode == 'gemini' else 'Local'}", css=CSS) as demo:
        gr.Markdown(
            "#   CHAT TEM (Kotokoli)\n"
            "### Parle en Tem, l'IA te répond en Tem !"
        )

        pret = (_gemini_model is not None) if mode == 'gemini' else (_model_local is not None)
        statut = '🟢 Prêt' if pret else '🔴 Non disponible'
        gr.Markdown(f"**Mode :** {'Gemini' if mode == 'gemini' else 'Local'} | {statut}")

        chatbot = gr.Chatbot(label="Conversation en Tem")
        with gr.Row():
            msg = gr.Textbox(label="Ton message en Tem", placeholder="Ex: Alafia", scale=4, container=False)
            send = gr.Button(" Envoyer", variant="primary", scale=1)

        with gr.Row():
            clear = gr.Button(" Nouvelle conversation")
            ex_btn = gr.Button(" Exemples")

        with gr.Accordion(" Phrases utiles", open=False):
            gr.HTML(PHRASES_HTML)

        temperature = gr.Slider(0.1, 1.5, value=0.8, step=0.1, label="Température", visible=(mode == 'local'))
        max_tokens = gr.Slider(10, 80, value=30, step=5, label="Max tokens", visible=(mode == 'local'))

        if mode == 'gemini':
            def respond(msg_text, chat_history):
                if not msg_text.strip():
                    yield "", chat_history
                    return
                yield from repondre_gemini(msg_text, chat_history)
        else:
            def respond(msg_text, chat_history, temp, max_tok):
                if not msg_text.strip():
                    yield "", chat_history
                    return
                yield from repondre_local(msg_text, chat_history, temp, max_tok)

        send.click(respond, [msg, chatbot, temperature, max_tokens] if mode == 'local' else [msg, chatbot], [msg, chatbot])
        msg.submit(respond, [msg, chatbot, temperature, max_tokens] if mode == 'local' else [msg, chatbot], [msg, chatbot])
        clear.click(lambda: ([], None), None, [chatbot, msg])

        examples_click_fn = lambda: (
            "Exemples en Tem :\n\n"
            "- Alafia\n"
            "- Mangourou alafia?\n"
            "- Banyaama si Kossi\n"
            "- A lafi do?\n"
            "- N sara m kong\n"
            "- Na wisi",
            []
        )
        ex_btn.click(examples_click_fn, None, [msg, chatbot])

    demo.launch(server_name="0.0.0.0", server_port=7861, share=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gemini', action='store_true')
    args = parser.parse_args()
    lancer('gemini' if args.gemini else 'local')
