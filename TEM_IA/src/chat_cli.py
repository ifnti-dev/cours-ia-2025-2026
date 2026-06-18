#!/usr/bin/env python3
"""
 CHAT TEM (Kotokoli) - Point d'entrée principal
 Utilisation :
   python src/chat_cli.py              → mode local (GPT-2 + LoRA)
   python src/chat_cli.py --gemini     → mode Gemini (recommandé pour conversation)
   python src/chat_cli.py --web        → interface web
   python src/chat_cli.py --help       → aide
"""
import sys, os

if __name__ == '__main__':
    args = sys.argv[1:]

    if '--web-ui' in args:
        os.system(f'{sys.executable} src/main.py')
    elif '--web' in args:
        if '--gemini' in args:
            os.system(f'{sys.executable} src/chat_tem_web.py --gemini')
        else:
            os.system(f'{sys.executable} src/chat_tem_web.py')
    elif '--gemini' in args or '-g' in args:
        from chat_tem import mode_gemini
        mode_gemini()
    elif '--help' in args or '-h' in args:
        print("""
 CHAT TEM (Kotokoli)

 Usage :
   python src/chat_cli.py              Mode local (GPT-2 + LoRA)
   python src/chat_cli.py --gemini     Mode Gemini (conversation en Tem)
   python src/chat_cli.py --web        Interface web (mode local)
   python src/chat_cli.py --web --gemini  Interface web (mode Gemini)
   python src/chat_cli.py --bilingue   Ancien chat bilingue (français + Tem)

 Commandes en cours de conversation :
   /help     Affiche l'aide
   /phrases  Exemples de phrases Tem
   /reset    Réinitialiser la conversation
   /quit     Quitter
        """)
    elif '--bilingue' in args:
        from chat_bilingue import mode_interactif
        mode_interactif()
    else:
        from chat_tem import mode_local
        mode_local()
