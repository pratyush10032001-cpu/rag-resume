import os
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

load_dotenv()

# Same embedding model as ingestion
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load existing ChromaDB
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

# Free LLM via Groq (llama3-8b is fast and free)
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

# Custom prompt — keeps answers grounded in your resume
prompt_template = """You are a helpful assistant answering questions about a candidate's resume.
Use ONLY the context below to answer. If the answer isn't in the context, say "I don't see that in the resume."

Context:
{context}

Question: {question}

Answer:"""

PROMPT = PromptTemplate(
    template=prompt_template,
    input_variables=["context", "question"]
)

# Build the RAG chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    chain_type_kwargs={"prompt": PROMPT},
    return_source_documents=True
)

# Interactive Q&A loop
print("Resume RAG ready! Ask anything about your resume.")
print("   Type 'quit' to exit\n")

while True:
    question = input("You: ").strip()
    if question.lower() in ["quit", "exit", "q"]:
        break
    if not question:
        continue

    result = qa_chain.invoke({"query": question})
    print(f"\nAssistant: {result['result']}")
    
    # Show which parts of resume were used
    print("\n📄Sources used:")
    for doc in result["source_documents"]:
        print(f"   Page {doc.metadata.get('page', '?')}: {doc.page_content[:80]}...")
    print()