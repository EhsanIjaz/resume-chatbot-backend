# app/ingest.py

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from loaders import load_resume, load_website


resume_docs = load_resume("data/resume.pdf")

web_docs = load_website("https://ehsanijaz.github.io/muhammadehsanijaz.github.io/")

docs = resume_docs + web_docs

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)

chunks = splitter.split_documents(docs)

embeddings = OpenAIEmbeddings()

vectorstore = FAISS.from_documents(chunks, embeddings)

vectorstore.save_local("vectorstore")