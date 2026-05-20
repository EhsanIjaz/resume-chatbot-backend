import os
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

def main():
    # 1. Define the URL of your GitHub Pages resume
    # TODO: Replace with your actual github.io URL
    resume_url = "https://muhammadehsanijaz.github.io" 
    
    print(import_status := f"🤖 Loading resume from {resume_url}...")

    # 2. Scrape and load the HTML content
    loader = WebBaseLoader(resume_url)
    docs = loader.load()

    # 3. Split the text into manageable chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(docs)

    # 4. Embed the chunks and store them in a temporary in-memory vector database
    print("📚 Indexing resume details...")
    embeddings = OpenAIEmbeddings()
    vector_store = Chroma.from_documents(chunks, embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})

    # 5. Define the LLM and the system prompt
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    
    system_prompt = (
        "You are a helpful AI assistant answering questions about a candidate's resume.\n"
        "Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, say that you don't know.\n"
        "Keep your answers concise, professional, and accurate to the context provided.\n\n"
        "Context:\n{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # 6. Create the Retrieval-QA Chain
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    print("\n✅ Bot is ready! Ask me anything about the resume. (Type 'exit' to quit)\n")

    # 7. Chat loop
    while True:
        user_input = input("You: ")
        if user_input.lower() in ['exit', 'quit']:
            print("Goodbye!")
            break
        
        if not user_input.strip():
            continue

        # Invoke the chain
        response = rag_chain.invoke({"input": user_input})
        
        print(f"\nBot: {response['answer']}\n")

if __name__ == "__main__":
    # Ensure API key is set
    if not os.environ.get("OPENAI_API_KEY"):
        print("❌ Error: Please set the OPENAI_API_KEY environment variable.")
    else:
        main()