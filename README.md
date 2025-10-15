# Local RAG System

A local Retrieval-Augmented Generation (RAG) system that allows you to ingest documents and ask questions about them using natural language. This system combines vector search with large language models to provide accurate, context-aware answers based on your documents.

## Features

- **Document Ingestion**: Supports PDF, TXT, and Markdown files
- **Vector Search**: Uses Qdrant vector database with sentence transformers
- **RAG Pipeline**: Combines retrieval with OpenAI generation (optional)
- **Local Processing**: Database runs on your machine (OpenAI calls are remote)
- **Configurable**: Environment-based configuration for easy customization

## Prerequisites

- Python 3.10+
- Docker Desktop (for running Qdrant vector database)
- (Optional) OpenAI API key for the generation step: `OPENAI_API_KEY`

## Setup Instructions

### 1. Set Up Python Development Environment

First, verify you have Python 3.10+ installed:

```bash
python --version
```

Create and activate a Python virtual environment:

```bash
# Create virtual environment
python -m venv rag-env

# Activate virtual environment
# On Windows:
rag-env\Scripts\activate
# On macOS/Linux:
source rag-env/bin/activate
```

Your command prompt should now show `(rag-env)` indicating the virtual environment is active.

**Note**: Remember to activate this virtual environment (`rag-env\Scripts\activate` on Windows or `source rag-env/bin/activate` on macOS/Linux) whenever you work on this project. To deactivate, simply run `deactivate`.

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Start Qdrant Vector Database

Spin up Qdrant locally using Docker:

```bash
docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant
```

This will start Qdrant on `localhost:6333` with the web interface available at `http://localhost:6334`.

### 4. Configure Environment (Optional)

Create a `.env` file in the project root to customize settings:

```env
# OpenAI Configuration (optional - only needed for RAG generation)
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini

# Embedding Model Configuration
EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Qdrant Configuration
QDRANT_HOST=localhost
QDRANT_PORT=6333
QDRANT_COLLECTION=docs

# RAG Configuration
TOP_K=6
CHUNK_SIZE=900
CHUNK_OVERLAP=150
```

All environment variables are optional and have sensible defaults.

### 5. Prepare Your Documents

Place your documents in the `data/` directory. Supported formats:
- **PDF files** (`.pdf`)
- **Text files** (`.txt`)
- **Markdown files** (`.md`)

The system supports nested directories within `data/`.

### 6. Ingest Your Documents

Run the ingestion script to process your documents and create vector embeddings:

```bash
python ingest.py
```

This will:
- Load the embedding model
- Create/recreate the Qdrant collection
- Process all documents in the `data/` directory
- Split text into chunks with overlap
- Generate embeddings for each chunk
- Store everything in Qdrant

### 7. Quick Retrieval Test

Test the retrieval functionality without generation:

```bash
python query.py
```

This will start an interactive prompt where you can enter queries. For each query, it will show the top 5 most relevant document chunks with their similarity scores and source documents.

### 8. Full RAG (Retrieve + Generate)

For complete RAG with generation, run:

```bash
python rag.py
```

This provides an interactive Q&A system that:
- Retrieves relevant context from your documents
- Uses OpenAI to generate answers based on the retrieved context
- Ensures answers are grounded in your document content

**Note**: Requires `OPENAI_API_KEY` to be set in your `.env` file.

## Usage Examples

### Basic Retrieval Test
```
Query (blank to exit): What is machine learning?

[1] score=0.8234 source=document.pdf
Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience...

[2] score=0.7561 source=ml_guide.md
Machine learning algorithms build mathematical models based on training data...
```

### RAG Q&A
```
RAG question (blank to exit): How does machine learning work?

--- Answer ---
Machine learning works by training algorithms on data to identify patterns and make predictions. The system learns from examples in the training data, adjusting its internal parameters to minimize errors and improve accuracy over time.
```

## Configuration Options

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | None | Your OpenAI API key (required for RAG) |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model to use for generation |
| `EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Sentence transformer model for embeddings |
| `QDRANT_HOST` | `localhost` | Qdrant server hostname |
| `QDRANT_PORT` | `6333` | Qdrant server port |
| `QDRANT_COLLECTION` | `docs` | Name of the Qdrant collection |
| `TOP_K` | `6` | Number of chunks to retrieve for RAG |
| `CHUNK_SIZE` | `900` | Size of text chunks (in tokens) |
| `CHUNK_OVERLAP` | `150` | Overlap between consecutive chunks |

## Architecture

The system consists of three main components:

1. **`ingest.py`**: Document processing pipeline
   - Loads and parses documents (PDF/TXT/MD)
   - Splits text into overlapping chunks
   - Generates vector embeddings
   - Stores data in Qdrant

2. **`query.py`**: Simple retrieval interface
   - Encodes queries to vectors
   - Searches Qdrant for similar chunks
   - Displays results with scores

3. **`rag.py`**: Full RAG pipeline
   - Retrieves relevant context
   - Builds prompts with context
   - Generates answers using OpenAI

## Troubleshooting

### Qdrant Connection Issues
- Ensure Docker is running
- Verify Qdrant container is started: `docker ps`
- Check ports aren't blocked by firewall

### Document Processing Issues
- Check file encodings (UTF-8 recommended)
- Verify file formats are supported
- Look for error messages during ingestion

### OpenAI API Issues
- Verify `OPENAI_API_KEY` is set correctly
- Check API quota and billing status
- Ensure model name is valid

### Performance Considerations
- Larger embedding models provide better quality but use more resources
- Adjust `CHUNK_SIZE` based on your documents
- Consider `TOP_K` value for retrieval quality vs speed