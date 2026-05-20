# app/loaders.py

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import WebBaseLoader


def load_resume(path: str):
    loader = PyPDFLoader(path)
    print(f"Resume_load : {loader}")
    return loader.load()


def load_website(url: str):
    loader = WebBaseLoader(url)
    return loader.load()