import os, sys
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

MODEL_PATH = Path(__file__).resolve().parent.parent / 'kotokoli_model_final'
BASE_MODEL = 'gpt2'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

PHRASES_EXEMPLES = [
    'Alafia',
    'N sara m do',
    'Banyaama si',
    'A lafi',
    'Nyana wisie',
    'Ni bi sembe',
    'Ou gni bi kpari kirim',
    'Kirim',
    'Lɩm',
    'Manguru alafia',
]


def charger_modele():
    if not MODEL_PATH.exists():
        return None, None
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
    tokenizer.add_special_tokens({'pad_token': '[PAD]', 'bos_token': '<|kotokoli|>'})
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL)
    base.resize_token_embeddings(len(tokenizer))
    model = PeftModel.from_pretrained(base, str(MODEL_PATH)).to(DEVICE)
    model.eval()
    return model, tokenizer


def predicteur(context, model, tok, top_k=5, temp=0.7):
    prompt = f'..tem\n{context}' if not context.startswith('..tem') else context
    inp = tok(prompt, return_tensors='pt').to(DEVICE)
    with torch.no_grad():
        logits = model(**inp).logits[0, -1, :] / temp
        probs = torch.softmax(logits, -1)
        top_p, top_i = torch.topk(probs, top_k * 3)
    cands, seen = [], set()
    for p, i in zip(top_p, top_i):
        t = tok.decode([i]).strip()
        if t and t not in seen and not t.startswith('<'):
            cands.append({'token': t, 'prob': round(p.item() * 100, 1)})
            seen.add(t)
        if len(cands) >= top_k:
            break
    return cands


def generateur(prompt, model, tok, max_new=50, temp=0.8):
    if not prompt.startswith('..tem'):
        prompt = f'..tem\n{prompt}'
    inp = tok(prompt, return_tensors='pt').to(DEVICE)
    with torch.no_grad():
        ids = model.generate(
            **inp, max_new_tokens=max_new, temperature=temp,
            do_sample=True, top_p=0.9, repetition_penalty=1.2,
            pad_token_id=tok.pad_token_id,
        )
    texte = tok.decode(ids[0], skip_special_tokens=False)
    if texte.startswith('..tem\n'):
        texte = texte[6:]
    return texte


def repondre(message, historique, mode, temperature, max_tokens):
    global _model, _tokenizer
    if _model is None:
        return (
            " Modele non trouve. Entraine d'abord le modele avec "
            "le notebook `kotokoli_finetune_colab.ipynb` "
            "puis relance cette interface.",
            historique,
        )
    if not message.strip():
        return "Veuillez entrer un message.", historique
    if mode == 'Prediction (mot suivant)':
        preds = predicteur(message, _model, _tokenizer, temp=temperature)
        if not preds:
            resultat = "Aucune prediction fiable."
        else:
            lignes = [f"**{message}** → mots suivants possibles :\n"]
            for i, p in enumerate(preds, 1):
                barre = '█' * int(p['prob'] / 5) + '░' * (20 - int(p['prob'] / 5))
                lignes.append(f"{i}. **{p['token']}**  {barre}  {p['prob']}%")
            suggestion = preds[0]['token']
            lignes.append(f"\n Suggestion : `{message} {suggestion}`")
            resultat = '\n'.join(lignes)
    else:
        resultat = generateur(message, _model, _tokenizer, max_new=max_tokens, temp=temperature)
    historique.append({"role": "user", "content": message})
    historique.append({"role": "assistant", "content": resultat})
    return '', historique


_modele_charge = False
_model, _tokenizer = None, None


def lancer():
    global _model, _tokenizer, _modele_charge
    import gradio as gr

    _model, _tokenizer = charger_modele()
    _modele_charge = _model is not None

    with gr.Blocks(
        title='Kotokoli Chat - IA Tem',
        theme=gr.themes.Soft(
            primary_hue=gr.themes.Color(
                c50='#fffbeb',
                c100='#fef3c7',
                c200='#fde68a',
                c300='#fcd34d',
                c400='#fbbf24',
                c500='#f59e0b',
                c600='#d97706',
                c700='#b45309',
                c800='#92400e',
                c900='#78350f',
                c950='#451a03',
            ),
            neutral_hue=gr.themes.Color(
                c50='#f0fdf4',
                c100='#dcfce7',
                c200='#bbf7d0',
                c300='#86efac',
                c400='#4ade80',
                c500='#22c55e',
                c600='#16a34a',
                c700='#15803d',
                c800='#166534',
                c900='#14532d',
                c950='#052e16',
            ),
        ),
    ) as demo:
        gr.Markdown(
            """
            #   KOTOKOLI CHAT
            ### IA parlant Tem (Temba)   Togo
            Tapez une phrase en Kotokoli (écriture TGS) et laissez l'IA prédire la suite !
            """
        )

        statut = ' Pret !' if _modele_charge else f' NON CHARGE - Entraine d abord le modele'
        couleur = '🟢' if _modele_charge else '🔴'
        gr.Markdown(f"**Modele :** {couleur}{statut}")

        with gr.Row():
            with gr.Column(scale=2):
                chatbot = gr.Chatbot(label='Conversation', height=400)
                msg = gr.Textbox(
                    label='Votre message en Kotokoli',
                    placeholder='Ex: Alafia',
                    scale=3,
                )
                with gr.Row():
                    envoyer = gr.Button(' Envoyer', variant='primary', scale=2)
                    vider = gr.Button(' Vider', variant='secondary', scale=1)

            with gr.Column(scale=1):
                mode = gr.Radio(
                    choices=['Prediction (mot suivant)', 'Generation (texte libre)'],
                    value='Prediction (mot suivant)',
                    label='Mode',
                )
                temperature = gr.Slider(
                    0.1, 1.5, value=0.7, step=0.1,
                    label='Temperature',
                    info='Plus haut = plus creatif',
                )
                max_tokens = gr.Slider(
                    10, 100, value=50, step=5,
                    label='Max tokens (mode generation)',
                )
                gr.Markdown(
                    """
                    **Phrases exemples :**
                    """ + '\n'.join(f'- {p}' for p in PHRASES_EXEMPLES) + """

                    ** Aide :**
                    - **Mode Prediction** : predit le mot suivant
                    - **Mode Generation** : genere une suite de texte
                    """
                )

        reponse = msg.submit(
            repondre, [msg, chatbot, mode, temperature, max_tokens],
            [msg, chatbot],
        )
        envoyer.click(
            repondre, [msg, chatbot, mode, temperature, max_tokens],
            [msg, chatbot],
        )
        vider.click(lambda: [], None, chatbot)
        msg.submit(
            repondre, [msg, chatbot, mode, temperature, max_tokens],
            [msg, chatbot],
        )

    demo.launch(share=False)


if __name__ == '__main__':
    lancer()
