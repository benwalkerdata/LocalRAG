# PDF Conversational Retrieval Chat App

Chat with your own PDF documents using local Large Language Models, LangChain, Ollama, Chroma, and Gradio. This app now allows users to select their knowledge base folder interactively when running the program.

## Features

- **Dynamic PDF Folder Selection**: Enter the path to your document folder interactively at startup.
- **PDF Document Ingestion**: Loads and processes all PDFs in the chosen folder (recursively).
- **Metadata Enrichment**: Automatically tags documents by their containing folder/category.
- **Semantic Chunking**: Splits documents into manageable chunks for efficient retrieval.
- **Vector Embedding**: Uses Ollama’s `nomic-embed-text` model for document embeddings.
- **Local Vector Store**: ChromaDB stores vectors for scalable question-answering.
- **Conversational Chat**: Retrieval-augmented answers with chat-aware context.
- **Easy-to-Use UI**: Chat directly in a browser via Gradio.


## Prerequisites

- Python **3.8+**[^3]
- Local installation of **Ollama** (see [Ollama documentation](https://ollama.com))
- Download models: `phi4:14b` and `nomic-embed-text` in Ollama
- Required Python packages listed below


## Installation

1. **Clone this repository**

```
git clone https://github.com/benwalkerdata/LocalRAG.git
cd LocalRAG 
```

2. **Prepare your documents**
    - Put your PDFs in any folder; subfolders are supported.
3. **Install dependencies**

```
pip install -r requirements.txt
```

Add these lines to `requirements.txt`:

```
langchain
langchain_ollama
langchain_chroma
gradio
python-dotenv
plotly
scikit-learn
numpy
matplotlib
```

4. **Setup Ollama**

```
ollama pull phi4:14b
ollama pull nomic-embed-text
ollama serve
```


## Usage

1. **Run the app:**

```
python app.py
```

2. **Enter the knowledge base path:**
    - At startup, you will be prompted:

```
Enter the path to your PDF folder...
```

    - Type in the full path (e.g., `my_docs`, `/home/user/pdfs`)
    - The app displays your chosen path and begins processing.
3. **Interact through the Gradio chat UI:**
    - The browser opens to a chat interface.
    - Ask questions about your documents; answers will reflect the content of your selected folder.

## Code Overview

- At startup, asks for the folder path via `input()`.
- Loads all PDFs recursively from that folder.
- Chunks and embeds documents for fast retrieval.
- Uses Ollama and Chroma for semantic search and chat.
- LangChain’s ConversationalRetrievalChain powers answering logic.
- Gradio provides a browser-based UI.


## Customization

- To change the embedding or LLM model, adjust the `MODEL` parameter.
- Chunk size and overlap are customizable in `CharacterTextSplitter`.
- Prompt messages and defaults can be edited to match user preferences.


## Troubleshooting

- If no PDFs detected, check the entered folder path for typos and permissions.
- Ollama server must be running and accessible.
- Ensure all requirements are installed, especially for LangChain and Gradio.


## License

MIT License (or as appropriate for your project).

***