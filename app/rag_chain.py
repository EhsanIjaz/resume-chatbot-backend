import os

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

from app.config import *
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from app.constant import PDF_PATH

# /media/ehsan/Data/Ehsan/projects/resume_project/config.env
print(DEFAULT_ENV_VARS_PATH)

load_dotenv(DEFAULT_ENV_VARS_PATH)

# RESUME_URL = "https://ehsanijaz.github.io/muhammadehsanijaz.github.io/"
# print("Loading documents...")
# loader = WebBaseLoader(RESUME_URL)

print("Loading resume from local data folder...")

loader = PyPDFLoader(PDF_PATH)


docs = loader.load()


print("Splitting documents...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
)

chunks = text_splitter.split_documents(docs)



print("Creating embeddings...")
openai_api_key = os.getenv("OPENAI_API_KEY")

if openai_api_key:
    print("OPEN API KEY ENGAGED")

embeddings = OpenAIEmbeddings()

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
)

retriever = vector_store.as_retriever(
    search_kwargs={"k": 2}
)


llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.2,
)


system_prompt = """
You are a helpful AI assistant answering questions about a candidate's resume.

Use the provided context to answer the question.

Rules:
- Be concise
- Be professional
- Only answer from context
- If answer is not available, say:
  "I could not find that information."

Context:
{context}
"""


prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)


question_answer_chain = create_stuff_documents_chain(
    llm,
    prompt,
)


rag_chain = create_retrieval_chain(
    retriever,
    question_answer_chain,
)


def ask(question: str) -> str:

    response = rag_chain.invoke(
        {"input": question}
    )

    return response["answer"]
