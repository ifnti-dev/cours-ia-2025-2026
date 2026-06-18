import os, sys, argparse
from pathlib import Path

CSS = """
:root {
  --bg: #111b21;
  --bg-card: #1f2c33;
  --bubble-user: #005c4b;
  --bubble-bot: #202c33;
  --text: #e9edef;
  --text-dim: #8696a0;
  --accent: #00a884;
  --border: #313d45;
  --input-bg: #1f2c33;
}

* { box-sizing: border-box; }

body {
  font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
  background: var(--bg);
  color: var(--text);
  min-height: 100vh;
  margin: 0;
  padding: 0;
}

.gradio-container {
  max-width: 100% !important;
  width: 100% !important;
  margin: 0 !important;
  padding: 0 !important;
  background: transparent !important;
}

.gradio-container .main {
  max-width: 100% !important;
  width: 100% !important;
  padding: 0 20px !important;
}

.gr-box, .gr-form, .panel {
  background: transparent !important;
  border: none !important;
}

h1, h2, h3 {
  font-weight: 700 !important;
}

.gr-button {
  border-radius: 8px !important;
  font-weight: 600 !important;
  border: none !important;
  background: var(--accent) !important;
  color: #fff !important;
}

.gr-button:hover { opacity: 0.85; }

.gr-button.secondary {
  background: var(--bg-card) !important;
  color: var(--text) !important;
}

textarea, input, .gr-input {
  background: var(--input-bg) !important;
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
  color: var(--text) !important;
}

textarea:focus, input:focus {
  border-color: var(--accent) !important;
  box-shadow: none !important;
}

.gr-chatbot {
  background: transparent !important;
  border: none !important;
}

.gr-chatbot .user {
  background: var(--bubble-user) !important;
  color: #e9edef !important;
  border-radius: 8px 0 8px 8px !important;
}

.gr-chatbot .assistant {
  background: var(--bubble-bot) !important;
  color: #e9edef !important;
  border-radius: 0 8px 8px 8px !important;
}

.gr-accordion {
  border: 1px solid var(--border) !important;
  border-radius: 8px !important;
  background: var(--bg-card) !important;
}

.gr-accordion .label {
  color: var(--text) !important;
  font-weight: 600 !important;
}

footer { display: none !important; }

.main { min-height: 100vh !important; display: flex !important; flex-direction: column !important; }
.main > div { flex: 1 !important; display: flex !important; flex-direction: column !important; }
.gr-chatbot { flex: 1 !important; min-height: 400px !important; }
"""

def verifier_modele_local():
    model_path = Path(__file__).resolve().parent.parent / 'kotokoli_model_final'
    return model_path.exists()

def creer_interface():
    import gradio as gr

    with gr.Blocks(
        title='Kotokoli IA',
    ) as demo:
        gr.HTML("""
        <style>
            body { background: #111b21 !important; }
            .gradio-container { background: transparent !important; }
        </style>
        """)

        gr.HTML("""
            <div style="text-align:center; padding:16px 0 8px 0;">
                <h1 style="font-size:2.2em; margin:0; color:#00a884;">TEM IA</h1>
                <p style="color:#8696a0; margin:4px 0 0 0; font-size:0.95em;">
                    Intelligence Artificielle pour la langue Tem du Togo
                </p>
            </div>
        """)
        modele_ok = verifier_modele_local()

        chatbot_local = gr.Chatbot(
            label="Conversation en Tem",
            avatar_images=(None, None),
        )
        with gr.Row():
            msg_local = gr.Textbox(
                label="",
                placeholder="Écris un message en Tem",
                scale=4,
                container=False,
            )
            send_local = gr.Button(" Envoyer", variant="primary", scale=1)
        with gr.Row():
            clear_local = gr.Button(" Nouvelle conversation", size="sm")
            if not modele_ok:
                gr.Markdown("⚠️ Modèle non trouvé. Entraîne d'abord le modèle.")

        import time as _time

        def respond_local(msg, history):
            if not msg.strip():
                yield "", history
                return
            from chat_tem import trouver_reponse_connue, trouver_reponse_similaire
            rep = trouver_reponse_connue(msg)
            if not rep:
                rep = trouver_reponse_similaire(msg)
            if not rep:
                rep = "madan nii kozo"
            history.append({"role": "user", "content": msg})
            history.append({"role": "assistant", "content": ""})
            current = ""
            for char in rep:
                current += char
                history[-1] = {"role": "assistant", "content": current}
                yield "", history
                _time.sleep(0.06)

        send_local.click(
            respond_local, [msg_local, chatbot_local],
            [msg_local, chatbot_local],
        )
        msg_local.submit(
            respond_local, [msg_local, chatbot_local],
            [msg_local, chatbot_local],
        )
        clear_local.click(lambda: ([], None), None, [chatbot_local, msg_local])

    return demo

if __name__ == '__main__':
    import gradio as gr
    parser = argparse.ArgumentParser(description='Kotokoli IA')
    parser.add_argument('--port', type=int, default=7860, help='Port (défaut: 7860)')
    args = parser.parse_args()

    demo = creer_interface()
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=False, css=CSS, theme=gr.themes.Default())
