from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
import json,os
from dotenv import load_dotenv
load_dotenv()
HISTORY_FILE = 'transformers-and-beyond/genai/basics/history.json'
model = ChatGroq(model= 'openai/gpt-oss-120b')

def load_history(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)[-10:]
    except Exception:
        return []

def save_history(path, user_msg, bot_msg):
    history = []
    if os.path.exists(path) and os.path.getsize(path) > 0:
        try:
            with open(path, "r", encoding="utf-8") as file:
                history = json.load(file)
        except Exception:
            history = []
    history.append({"role": "user", "content": user_msg})
    history.append({"role": "assistant", "content": bot_msg})
    with open(path, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4, ensure_ascii=False)


paraer = 