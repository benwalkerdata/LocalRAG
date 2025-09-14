#==================================
# Import Modules
#==================================
import os
import glob
from dotenv import load_dotenv
import gradio as gr
from langchain.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.chains import ConversationalRetrievalChain
from langchain.chains import ConversationalRetrievalChain
from langchain.schema import Document
from langchain_ollama import OllamaEmbeddings, ChatOllama
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import numpy as np
import plotly.graph_objects as go
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain_chroma import Chroma

# ===============================
# Configuration
# ===============================
MODEL = "phi4:14b"
db_name = "vector_db"
base_url = "http://localhost:11434"
kb = input("Enter the path to your PDF folder...")
print(f"Your knowledge base is set to {kb}")

# Path pattern to locate all PDF files in the knowledge-base directory and subdirectories
folders =  glob.glob("knowledge-base/**/*.pdf")

# ===============================
# Helper Function: Add Metadata
# ===============================
def add_metadata(doc, doc_type):
    """
    Adds metadata to a Document object indicating the document type (folder name).
    
    Args:
        doc (Document): The input document to enrich.
        doc_type (str): The type of document (e.g., "sales", "research") derived from folder name.
    
    Returns:
        Document: The enriched document with added metadata.
    """
    doc.metadata["doc_type"] = doc_type
    return doc

# ===============================
# Document Loading and Processing
# ===============================
documents = []
doc_count = 0

# Iterate over each PDF file path found
for f in folders:
    # Extract folder name (document type) from the file path
    doc_type = os.path.basename(os.path.dirname(f))
    # Load documents from the PDF using PyPDFLoader
    loader = PyPDFLoader(f)
    folder_docs = loader.load()

    # Enrich each document with metadata and append to the list
    documents.extend([add_metadata(doc, doc_type) for doc in folder_docs])
    doc_count += 1

# Split documents into smaller chunks for efficient vector storage
text_splitter = CharacterTextSplitter(chunk_size=20, chunk_overlap=7)
chunks = text_splitter.split_documents(documents)

# Print summary of the document processing
print(f"Total number of chunks: {len(chunks)}")
print(f"Total documents: {doc_count}")
print(f"Document types found: {set(doc.metadata['doc_type']for doc in documents)}")

# ===============================
# Vector Store Setup
# ===============================
# Initialize Ollama embeddings using the nomic-embed-text model
embeddings = OllamaEmbeddings(model="nomic-embed-text", base_url=base_url)

# If the vector database already exists, delete its collection to start fresh
if os.path.exists(db_name):
    Chroma(persist_directory=db_name, embedding_function=embeddings).delete_collection()

# Create a vector store from the document chunks
vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=db_name)
print(f"VectorStore created with {vectorstore._collection.count()}")

# Retrieve collection details for debugging
collection = vectorstore._collection
count = collection.count()

# Sample embedding for dimensionality check
sample_embedding = collection.get(limit=1, include=["embeddings"])["embeddings"][0]
dimensions = len(sample_embedding)
print(f"There are {count:,} vectors with {dimensions:,} dimensions in the vector store")

# ===============================
# LLM and Memory Setup
# ===============================
# Initialize the LLM using the specified Ollama model
llm = ChatOllama(
    model = MODEL,
    base_url = base_url,
    temperature = 0.7,
)

# Set up conversation memory to maintain chat history
memory = ConversationBufferMemory(memory_key='chat_history', return_messages=True)

# Create a retriever from the vector store for querying
retriever = vectorstore.as_retriever()
memory = ConversationBufferMemory(memory_key='chat_history', return_messages=True)

# Build a conversational retrieval chain with LLM and memory
conversation_chain = ConversationalRetrievalChain.from_llm(llm=llm, retriever=retriever, memory=memory)

# ===============================
# Chat Function
# ===============================
def chat(question, history):
    """
    Processes a user question using the conversational retrieval chain.
    
    Args:
        question (str): The user's question to be answered.
        history (list): List of previous conversation messages (chat history).
    
    Returns:
        str: The model-generated answer to the question.
    """
    result = conversation_chain.invoke({"question": message})
    return result["answer"]

# ===============================
# Gradio Interface Setup
# ===============================
demo = gr.ChatInterface(fn=chat, type="messages")

# Launch in browser
demo.launch(inbrowser=True)