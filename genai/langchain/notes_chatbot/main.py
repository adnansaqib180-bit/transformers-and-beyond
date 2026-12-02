print('libraries are loading ..................')
import os,json
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
load_dotenv()
from langchain_core.runnables import RunnableLambda,RunnableParallel,RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
HISTORY_FILE ='transformers-and-beyond/genai/langchain/notes_chatbot/history.json'
def load_history(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    try:
        with open(path, "r", encoding="utf-8") as file:
            history = json.load(file)[-10:]
            return history 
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


main_model = ChatGroq(model= 'openai/gpt-oss-120b')
parser =  StrOutputParser()

prompt_simplechat = PromptTemplate.from_template('''
     You are a helpful assistant. who gives short and point to point asnwer to user untill he/se wants detail"
     --- Chat History (First 15 Messages) ---
    {history}

    --- User Question ---
    {question}

''')

while True:
    print('\n=-=-==-=-=-=-=-=-=- chat bot -=-=-=-=-=-=-=-=-=-=-=-=-=-')
    print('\n =-=-=-=-=- select -=-=-=-=-=')
    print('\n 1. simple chat ')
    print('\n 2. chat with pdf  ')

    user = input('\n enter your choice :::---> ')
    if user == '1'.strip():
        parallel_chain = RunnableParallel({
            'question' : RunnablePassthrough(),
            'history' :  RunnableLambda(lambda _: load_history(HISTORY_FILE))
            }
        )
        main_chain = prompt_simplechat  | main_model | parser 
        active_chain = parallel_chain | main_chain
        break
    elif user == '2'.strip():
        prompt_docschat  = PromptTemplate.from_template('''
        You are a helpful assistant.
        -------------- last chats : --------------
        {history}
        -----------------------------------------
        Answer the question based on the context provided below.
        If the answer is not in the context, simply state, 'I could not find the answer to this in the document.'

        --------------- Context: -----------
        {context}
        ------------------------------------
        user : {question}
        ''')

        pdf_path = input("PDF file ka path dalein: ").strip('"')
        docs = PyPDFLoader(pdf_path).load()
        chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(docs)
        embeddings= GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
        vector_db = Chroma.from_documents(chunks, embeddings)
        retriever = vector_db.as_retriever(search_kwargs={"k": 3})
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        parallel_chain = RunnableParallel(
            {'context' : retriever | RunnableLambda(format_docs),
            'question' : RunnablePassthrough(),
            'history' :  RunnableLambda(lambda _: load_history(HISTORY_FILE))
            }
        )
        simple_chian = prompt_docschat | main_model | parser 

        docs_chian = parallel_chain | simple_chian
        active_chain = docs_chian
        break
    else:
        print('invalid input')

while True:
    query = input("\nYou: ")
    if query.lower() in ["exit", "quit"]:
        print("Allah Hafiz!")
        break
    
    answer = active_chain.invoke(query)
    save_history(HISTORY_FILE,query,answer)
    print("Bot:", answer)