import os
import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

st.set_page_config(page_title="AI Notes Assistant", layout="centered")

FILE_PATH = r'c:\Users\USER\OneDrive\Desktop\my projects\transformers-and-beyond\genai\langchain\notes_chatbot\memory.txt'

st.title("Smart Notes Chatbot")
st.caption("Powered by Groq & LangChain - Permanent Memory Enabled")

def load_history():
    messages = []
    if os.path.exists(FILE_PATH):
        with open(FILE_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("USER: "):
                    messages.append({"role": "user", "content": line[6:].strip()})
                elif line.startswith("BOT: "):
                    messages.append({"role": "assistant", "content": line[5:].strip()})
    return messages

def save_message(role, content):
    clean_content = str(content).replace("\n", " ")
    prefix = "USER: " if role == "user" else "BOT: "
    with open(FILE_PATH, "a", encoding="utf-8") as f:
        f.write(prefix + clean_content + "\n")
        f.flush()
        os.fsync(f.fileno())

if "display_messages" not in st.session_state:
    st.session_state.display_messages = load_history()

for msg in st.session_state.display_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

client = ChatGroq(model="openai/gpt-oss-120b")

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant who gives short and to-the-point answers until the user asks for details."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{query}")
])

chain = prompt | client

query = st.chat_input("Apna sawal yahan likhein...")

if st.session_state.display_messages:
    if st.button("Clear Chat"):
        st.session_state.display_messages = []
        st.rerun()

if query:
    with st.chat_message("user"):
        st.markdown(query)
    save_message("user", query)
    st.session_state.display_messages.append({"role": "user", "content": query})

    all_saved_messages = load_history()
    langchain_history = []
    for m in all_saved_messages[:-1][-20:]:
        if m["role"] == "user":
            langchain_history.append(HumanMessage(content=m["content"]))
        else:
            langchain_history.append(AIMessage(content=m["content"]))

    with st.chat_message("assistant"):
        full_response = st.write_stream(
            chain.stream({"chat_history": langchain_history, "query": query})
        )

    save_message("assistant", full_response)
    st.session_state.display_messages.append({"role": "assistant", "content": full_response})
