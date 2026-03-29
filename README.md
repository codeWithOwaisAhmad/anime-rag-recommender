# 🎌 Anime RAG Recommender — Complete Project Guide

> **An end-to-end RAG-based (Retrieval-Augmented Generation) anime recommendation system that understands natural language preferences, searches through a database of 269 anime synopses using semantic similarity, and generates personalized recommendations powered by LangChain, Groq LLaMA 3.1, ChromaDB, and Streamlit.**

---

## 📌 Table of Contents

1. [What This Project Actually Does](#-what-this-project-actually-does)
2. [How It Works — The Big Picture](#-how-it-works--the-big-picture)
3. [Tech Stack Breakdown](#-tech-stack-breakdown)
4. [Project Structure — File by File](#-project-structure--file-by-file)
5. [End-to-End Pipeline Deep Dive](#-end-to-end-pipeline-deep-dive)
   - [Step 1: The Dataset](#step-1-the-dataset)
   - [Step 2: Data Loading & Processing](#step-2-data-loading--processing)
   - [Step 3: Vector Store (Embedding & ChromaDB)](#step-3-vector-store-embedding--chromadb)
   - [Step 4: The Prompt Template (Shaping AI Behavior)](#step-4-the-prompt-template-shaping-ai-behavior)
   - [Step 5: The Recommender (RAG Chain)](#step-5-the-recommender-rag-chain)
   - [Step 6: The Pipeline (Orchestration Layer)](#step-6-the-pipeline-orchestration-layer)
   - [Step 7: Streamlit App (The Interface)](#step-7-streamlit-app-the-interface)
6. [Configuration & Environment Variables](#-configuration--environment-variables)
7. [Utility Modules (Logging & Exception Handling)](#-utility-modules-logging--exception-handling)
8. [How to Run This Project Locally](#-how-to-run-this-project-locally)
9. [Docker Containerization](#-docker-containerization)
10. [Kubernetes Deployment](#-kubernetes-deployment)
11. [How a User Query Flows Through the System](#-how-a-user-query-flows-through-the-system)
12. [Key Design Decisions Explained](#-key-design-decisions-explained)

---

## 🎯 What This Project Actually Does

Imagine you want a new anime to watch but you don't know the exact title — you just know you want something like *"a dark psychological thriller with mind games"* or *"a light-hearted school comedy with romance."*

This project builds an **AI-powered recommendation system** that understands those natural language descriptions and recommends **exactly 3 anime** that match your preferences — complete with plot summaries and explanations of why each anime fits what you're looking for.

**This is NOT a traditional recommendation system** (no collaborative filtering, no user-item matrices, no watch history). Instead, it uses **RAG (Retrieval-Augmented Generation)** — a technique where the AI first **retrieves** the most relevant anime from a knowledge base, then **generates** a thoughtful, contextual recommendation grounded in actual anime data. This means the AI doesn't hallucinate — it answers based on real anime synopses and genres.

**Example interaction:**
```
User: "I want something like a survival game anime with smart strategies"

AI Response:
1. Death Note — A high school student finds a supernatural notebook...
   Why: Features intense intellectual battles and strategic mind games...

2. Code Geass — In an alternate timeline, a brilliant student gains...
   Why: Combines survival elements with complex strategic planning...

3. Kaiji — A down-on-his-luck man is forced to compete in...
   Why: Pure survival game anime centered on gambling and strategy...
```

---

## 🔄 How It Works — The Big Picture

Here's the complete flow from data to recommendation:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         END-TO-END PIPELINE                            │
│                                                                        │
│  CSV Dataset (269 anime — titles, synopses, genres)                    │
│       │                                                                │
│       ▼                                                                │
│  DataLoader: Reads CSV → Merges title + synopsis + genres              │
│  into a single "combined_info" text per anime → Saves processed CSV    │
│       │                                                                │
│       ▼                                                                │
│  VectorStoreBuilder: Loads processed CSV → Splits into chunks          │
│  → Embeds with all-MiniLM-L6-v2 → Stores vectors in ChromaDB (local)  │
│       │                                                                │
│       ▼                                                                │
│  AnimeRecommender: On every user query —                               │
│    1. Embeds the user's natural language query                         │
│    2. ChromaDB retrieves the most similar anime documents              │
│    3. Retrieved anime info + query → fed into Groq LLaMA 3.1 8B       │
│    4. LLM generates 3 recommendations with plot + match reasoning      │
│       │                                                                │
│       ▼                                                                │
│  Streamlit App: Interactive web UI with text input + rendered output    │
│       │                                                                │
│       ▼                                                                │
│  Docker → Kubernetes (production deployment)                           │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 🧱 Tech Stack Breakdown

| Component | Technology | Why It's Used |
|-----------|------------|---------------|
| **LLM (Answer Generation)** | Groq + LLaMA 3.1 8B Instant | Groq provides ultra-fast inference on custom LPU hardware. LLaMA 3.1 8B is powerful yet lightweight — perfect for recommendation text generation |
| **Embedding Model** | HuggingFace `all-MiniLM-L6-v2` | Lightweight, fast, open-source sentence embedding model. Converts text → 384-dimensional vectors for semantic search |
| **Vector Database** | ChromaDB (local) | Lightweight, file-based vector database. Stores embeddings locally in `chroma_db/` — no cloud setup required |
| **Orchestration Framework** | LangChain | Chains together retrieval, prompting, and LLM calls using LCEL (LangChain Expression Language) pipe syntax |
| **Web Framework** | Streamlit | Python-native web app framework. Instant UI from Python code — no HTML/CSS/JS needed |
| **Data Processing** | Pandas | Reads and processes CSV data into structured formats |
| **Text Splitting** | LangChain `CharacterTextSplitter` | Splits long documents into manageable chunks for embedding |
| **Containerization** | Docker | Packages the entire app into a portable container |
| **Orchestration** | Kubernetes | Deploys and manages containers at scale with load balancing |
| **Configuration** | python-dotenv | Loads sensitive API keys from `.env` file |

### RAG vs. ChromaDB vs. AstraDB — Why Local?

This project uses **ChromaDB** (local file-based vector store) instead of a cloud database like AstraDB. This means:
- **No cloud account needed** — everything runs on your machine
- **Faster development** — no network latency for vector searches
- **Pre-built database shipped with the repo** — the `chroma_db/` directory already contains all 269 embedded anime, so you don't even need to run the ingestion step
- **Tradeoff:** Not suitable for production at scale (a cloud vector DB would be better for millions of documents)

---

## 📁 Project Structure — File by File

```
anime-rag-recommender/
│
├── app/
│   ├── __init__.py                 # Makes this a Python package
│   └── app.py                      # 🚀 Streamlit web application (entry point for users)
│
├── src/                            # 🧠 Core ML/RAG pipeline
│   ├── __init__.py                 # Makes this a Python package
│   ├── data_loader.py              # 📊 Reads CSV, merges columns, creates processed dataset
│   ├── vector_store.py             # 📥 Embeds documents + stores/loads ChromaDB vector store
│   ├── prompt_template.py          # 📝 Defines the LLM prompt (how the AI should respond)
│   └── recommender.py              # 🔗 Builds the RAG chain (retrieval → prompt → LLM → output)
│
├── pipeline/                       # 🔄 Orchestration layer
│   ├── __init__.py                 # Makes this a Python package
│   └── pipeline.py                 # 🎯 Ties everything together into a single recommend() call
│
├── config/
│   ├── __init__.py                 # Makes this a Python package
│   └── config.py                   # ⚙️ Centralized configuration (API key, model name)
│
├── utils/                          # 🛠 Utility modules
│   ├── __init__.py                 # Makes this a Python package
│   ├── logger.py                   # 📋 Logging configuration (date-based log files)
│   └── custom_exception.py         # ⚠️ Custom exception with file/line number tracking
│
├── data/
│   ├── anime_with_synopsis.csv     # 📊 Original dataset (269 anime — ID, name, score, genres, synopsis)
│   └── anime_updated.csv           # 📊 Processed dataset (269 rows — single "combined_info" column)
│
├── chroma_db/                      # 💾 Pre-built vector database (already embedded — ready to use)
│   ├── chroma.sqlite3              # SQLite metadata store for ChromaDB
│   └── 8e94799e-.../               # HNSW index files (the actual vector embeddings)
│       ├── data_level0.bin         # Vector data
│       ├── header.bin              # Index header
│       ├── length.bin              # Length metadata
│       └── link_lists.bin          # HNSW graph links
│
├── .env                            # 🔐 API keys (you fill these in)
├── .gitignore                      # 🚫 Files excluded from Git
├── requirements.txt                # 📋 Python dependencies
├── setup.py                        # 📦 Package installer
├── DockerFile                      # 🐳 Docker build instructions
├── llmops-k8s.yaml                 # ☸️ Kubernetes Deployment + Service manifest
└── LICENSE                         # 📄 MIT License
```

---

## 🔬 End-to-End Pipeline Deep Dive

### Step 1: The Dataset

**File:** `data/anime_with_synopsis.csv` (Original)

This is where everything starts. The dataset contains **269 anime** titles sourced from MyAnimeList (MAL).

**CSV columns:**

| Column | Description | Example |
|--------|-------------|---------|
| `MAL_ID` | MyAnimeList unique identifier | `1` |
| `Name` | Anime title | `Cowboy Bebop` |
| `Score` | MAL community rating | `8.78` |
| `Genres` | Comma-separated genre list | `Action, Adventure, Comedy, Drama, Sci-Fi, Space` |
| `sypnopsis` | Detailed plot summary | `"In the year 2071, humanity has colonized several..."` |

**The dataset spans 40+ genres including:**

Action, Adventure, Comedy, Drama, Fantasy, Horror, Mecha, Mystery, Psychological, Romance, Sci-Fi, School, Seinen, Shounen, Slice of Life, Sports, Supernatural, Thriller, and more.

**Some notable anime in the dataset:**
Cowboy Bebop, Trigun, Naruto, One Piece, Monster, Eyeshield 21, School Rumble, Initial D, Witch Hunter Robin, and 260+ more.

**Why are synopses important?** Unlike simple tag-based recommendation (where you just filter by genre), synopses contain rich semantic information — themes, character dynamics, tone, setting details. RAG leverages this richness. When a user asks for "anime with smart protagonists who use strategy," the system can match on synopsis content describing intellectual battles, not just genre tags.

---

**File:** `data/anime_updated.csv` (Processed)

This is the **output** of the data processing step. It has a single column:

| Column | Description |
|--------|-------------|
| `combined_info` | Concatenation of title + synopsis + genres into one searchable text block |

**Example row:**
```
Title: Cowboy Bebop Overview: In the year 2071, humanity has colonized
several of the planets and moons of the solar system... Genres: Action,
Adventure, Comedy, Drama, Sci-Fi, Space
```

**Why combine everything into one field?** When this text gets embedded into a vector, the embedding model captures the semantic meaning of the **entire context** — the title, what the anime is about, AND its genres — all in a single vector. This makes similarity search much more effective than embedding each field separately.

---

### Step 2: Data Loading & Processing

**File:** `src/data_loader.py`

```python
import pandas as pd

class AnimeDataLoader():
    def __init__(self, original_csv: str, processed_csv: str):
        self.original_csv = original_csv
        self.processed_csv = processed_csv

    def load_and_process(self):
        df = pd.read_csv(self.original_csv, encoding='utf-8', on_bad_lines='skip').dropna()
        required_columns = {'Name', 'Genres', 'sypnopsis'}

        missing = required_columns - set(df.columns)
        if missing:
            raise ValueError("Missing Column in CSV File.")

        df['combined_info'] = (
            "Title: " + df["Name"] + " Overview: " + df['sypnopsis'] + "Genres: " + df['Genres']
        )

        df[['combined_info']].to_csv(self.processed_csv, index=False, encoding='utf-8')

        return self.processed_csv
```

**What this does, line by line:**

1. **`__init__`**: Takes two file paths — where to read the raw data from, and where to save the processed version to.

2. **`pd.read_csv(..., on_bad_lines='skip').dropna()`**: 
   - Reads the CSV with UTF-8 encoding
   - `on_bad_lines='skip'` — if any CSV row is malformed (wrong number of columns, encoding issues), it's silently skipped instead of crashing the entire pipeline
   - `.dropna()` — removes any rows with missing values. We can't create meaningful embeddings from incomplete data

3. **Validation check**: Ensures the CSV has the three required columns (`Name`, `Genres`, `sypnopsis`). If any are missing, it raises a clear error immediately rather than failing mysteriously later in the pipeline.

4. **Creates `combined_info`**: Concatenates three columns into a single text string per anime:
   ```
   "Title: {Name} Overview: {sypnopsis}Genres: {Genres}"
   ```
   The prefixes `Title:`, `Overview:`, and `Genres:` are important — they give the embedding model structural hints about what each piece of text represents.

5. **Saves to processed CSV**: Only the `combined_info` column is saved. The original columns aren't needed anymore — the combined text has all the information the vector store needs.

6. **Returns the path** to the processed CSV so the next stage can pick it up.

---

### Step 3: Vector Store (Embedding & ChromaDB)

**File:** `src/vector_store.py`

```python
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_huggingface import HuggingFaceEmbeddings

from dotenv import load_dotenv
load_dotenv()

class VectorStoreBuilder():
    def __init__(self, csv_path: str, persis_dir: str = "chroma_db"):
        self.csv_path = csv_path
        self.persis_dir = persis_dir
        self.embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    def build_and_save_vector_store(self):
        loader = CSVLoader(
            file_path=self.csv_path,
            encoding='utf-8',
            metadata_columns=[]
        )

        data = loader.load()

        splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
        text = splitter.split_documents(data)

        Chroma.from_documents(text, self.embedding, persist_directory=self.persis_dir)

    def load_vector_store(self):
        return Chroma(persist_directory=self.persis_dir, embedding_function=self.embedding)
```

**Breaking this down component by component:**

#### 3a. The Embedding Model

```python
self.embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
```

- **`all-MiniLM-L6-v2`** is a sentence-transformers model from HuggingFace
- It converts any text into a **384-dimensional vector** representing its semantic meaning
- "MiniLM" means it's a distilled (compressed) version of a larger model — small enough to run on CPU but still highly effective
- The model runs **locally** — downloaded from HuggingFace Hub on first use, then cached
- Why this model and not BGE? It's lighter (22M parameters vs. 110M for BGE), faster, and perfectly suitable for this dataset size

#### 3b. Building the Vector Store (`build_and_save_vector_store`)

**Step 1 — Load CSV as LangChain Documents:**
```python
loader = CSVLoader(file_path=self.csv_path, encoding='utf-8', metadata_columns=[])
data = loader.load()
```
- `CSVLoader` is LangChain's utility for loading CSV files
- Each row becomes a LangChain `Document` object with the row content as `page_content`
- `metadata_columns=[]` means no extra columns are stored as metadata — the `combined_info` text IS the content

**Step 2 — Split into Chunks:**
```python
splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
text = splitter.split_documents(data)
```
- `chunk_size=1000` — each text chunk is at most 1000 characters long
- `chunk_overlap=0` — no overlap between consecutive chunks (each chunk is independent)
- **Why split?** Some anime synopses are very long. Embedding models have input length limits, and shorter chunks produce more focused embeddings. If a synopsis is 800 characters, it stays as one chunk. If it's 2500 characters, it gets split into 3 chunks.

**Step 3 — Embed and Store:**
```python
Chroma.from_documents(text, self.embedding, persist_directory=self.persis_dir)
```
- Each chunk is sent through `all-MiniLM-L6-v2` → produces a 384-dim vector
- The vector + the original text are stored in ChromaDB
- `persist_directory="chroma_db"` means the database is saved to disk as files
- ChromaDB uses **HNSW (Hierarchical Navigable Small World)** indexing — an efficient algorithm for approximate nearest neighbor search

**What's actually stored in `chroma_db/`?**

```
chroma_db/
├── chroma.sqlite3                    # SQLite database storing document text and metadata
└── 8e94799e-.../                     # HNSW index directory
    ├── data_level0.bin               # The actual 384-dim vectors (1.6 MB for 269 anime)
    ├── header.bin                    # Index configuration (dimensions, distance metric)
    ├── length.bin                    # Vector count and size metadata
    └── link_lists.bin               # HNSW graph connections for fast search
```

The repo ships with this `chroma_db/` directory **pre-built**, so you don't need to run the embedding step. The API just loads the existing store.

#### 3c. Loading the Vector Store (`load_vector_store`)

```python
def load_vector_store(self):
    return Chroma(persist_directory=self.persis_dir, embedding_function=self.embedding)
```

- Reconnects to the existing ChromaDB directory
- The embedding function must match what was used to build the store (same `all-MiniLM-L6-v2` model)
- Returns a Chroma object that supports `.as_retriever()` for use in RAG chains

---

### Step 4: The Prompt Template (Shaping AI Behavior)

**File:** `src/prompt_template.py`

```python
from langchain.prompts import PromptTemplate

def get_anime_prompt():
    template = """
You are an expert anime recommender. Your job is to help users find the perfect anime
based on their preferences.

Using the following context, provide a detailed and engaging response to the user's question.

For each question, suggest exactly three anime titles. For each recommendation, include:
1. The anime title.
2. A concise plot summary (2-3 sentences).
3. A clear explanation of why this anime matches the user's preferences.

Present your recommendations in a numbered list format for easy reading.

If you don't know the answer, respond honestly by saying you don't know — do not fabricate
any information.

Context:
{context}

User's question:
{question}

Your well-structured response:
"""

    return PromptTemplate(template=template, input_variables=["context", "question"])
```

**Why this prompt is designed the way it is:**

1. **Role assignment** — *"You are an expert anime recommender"*: Sets the persona. LLMs respond better when given a clear role.

2. **Exactly three recommendations**: Without this constraint, the LLM might suggest 1 or 10 anime. Fixing it at 3 keeps responses focused and consistent.

3. **Structured output format** — title, summary, why it matches: Forces the LLM to explain its reasoning, not just list names. This makes recommendations more useful because the user understands *why* each anime was suggested.

4. **Anti-hallucination instruction** — *"do not fabricate any information"*: RAG systems work because the LLM uses retrieved context. This instruction reinforces that behavior.

5. **Two input variables:**
   - `{context}` — will be filled with the retrieved anime documents from ChromaDB
   - `{question}` — will be filled with the user's natural language query

---

### Step 5: The Recommender (RAG Chain)

**File:** `src/recommender.py`

```python
from langchain_groq import ChatGroq
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser
from src.prompt_template import get_anime_prompt


class AnimeRecommender:
    def __init__(self, retriever, api_key: str, model_name: str):
        self.llm = ChatGroq(api_key=api_key, model=model_name, temperature=0)
        self.prompt = get_anime_prompt()
        self.retriever = retriever

        self.qa_chain = (
            {
                "context": self.retriever,
                "question": RunnablePassthrough()
            }
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    def get_recommendation(self, query: str):
        return self.qa_chain.invoke(query)
```

**This is the heart of the system. Let's break down every piece:**

#### 5a. The LLM

```python
self.llm = ChatGroq(api_key=api_key, model=model_name, temperature=0)
```

- **Groq** is an inference platform that runs LLMs on custom LPU (Language Processing Unit) hardware — inference is extremely fast (often 10x faster than GPU)
- **LLaMA 3.1 8B Instant** (`llama-3.1-8b-instant`) — Meta's open-source model, 8 billion parameters
- **`temperature=0`**: Fully deterministic. No randomness in responses. The same query will always produce the same recommendation. This is intentional for a recommendation system — you want consistency, not creativity.

#### 5b. The LCEL Chain (LangChain Expression Language)

```python
self.qa_chain = (
    {
        "context": self.retriever,
        "question": RunnablePassthrough()
    }
    | self.prompt
    | self.llm
    | StrOutputParser()
)
```

This is LangChain's **pipe syntax** — a clean way to build processing pipelines. Let's trace what happens when `query = "dark psychological anime"`:

**Stage 1 — Input Dictionary:**
```python
{
    "context": self.retriever,        # retriever receives the query → returns matching documents
    "question": RunnablePassthrough()  # passes the query through unchanged
}
```
- `self.retriever` gets the query → embeds it → searches ChromaDB → returns the most semantically similar anime documents
- `RunnablePassthrough()` simply passes the raw query string forward as-is
- Output: `{"context": [Document(Death Note...), Document(Monster...), ...], "question": "dark psychological anime"}`

**Stage 2 — Prompt Template:**
```python
| self.prompt
```
- The `{context}` and `{question}` placeholders in the template get filled with the retrieved documents and user query
- Output: A fully formatted prompt string ready for the LLM

**Stage 3 — LLM:**
```python
| self.llm
```
- The formatted prompt is sent to Groq's LLaMA 3.1 for generation
- Output: An `AIMessage` object containing the recommendation text

**Stage 4 — Output Parser:**
```python
| StrOutputParser()
```
- Extracts the plain text string from the `AIMessage` object
- Output: A clean string like `"1. Death Note — A high school student discovers..."`

#### 5c. The Recommend Method

```python
def get_recommendation(self, query: str):
    return self.qa_chain.invoke(query)
```

- `.invoke(query)` triggers the entire chain end-to-end
- Takes a single string input, returns a single string output
- The chain handles retrieval, prompting, LLM call, and parsing internally

---

### Step 6: The Pipeline (Orchestration Layer)

**File:** `pipeline/pipeline.py`

> **Note:** This is the **orchestration layer** that ties all components together. It is imported by the Streamlit app as `from pipeline.pipeline import AnimeRecommendationPipeline`.

The pipeline class is what connects all the individual pieces:

```
AnimeRecommendationPipeline
├── Initializes DataLoader (or skips if processed CSV exists)
├── Initializes VectorStoreBuilder → loads pre-built ChromaDB
├── Creates a retriever from the vector store
├── Initializes AnimeRecommender with retriever + LLM config
└── Exposes recommend(query) → calls recommender.get_recommendation(query)
```

**What happens during initialization (`__init__`):**

1. **Data Loading**: Checks if the processed CSV (`anime_updated.csv`) already exists. If not, runs `AnimeDataLoader` to process the raw CSV. If it does exist, skips this step entirely.

2. **Vector Store**: Checks if `chroma_db/` already exists with embedded data. If yes, calls `load_vector_store()` to reconnect. If no, calls `build_and_save_vector_store()` to embed all documents from scratch.

3. **Retriever Creation**: Calls `.as_retriever()` on the Chroma vector store. This creates a LangChain retriever that, given a query, returns the most similar documents.

4. **Recommender Setup**: Creates an `AnimeRecommender` instance, passing in the retriever, Groq API key, and model name from config.

**What happens during `recommend(query)`:**

Simply delegates to `self.recommender.get_recommendation(query)` — the full RAG chain fires.

---

### Step 7: Streamlit App (The Interface)

**File:** `app/app.py`

```python
import streamlit as st
from pipeline.pipeline import AnimeRecommendationPipeline
from dotenv import load_dotenv

st.set_page_config(page_title="Anime Recommender", layout="wide")

load_dotenv()

@st.cache_resource
def init_pipeline():
    return AnimeRecommendationPipeline()

pipeline = init_pipeline()

st.title("Anime Recommender System")

query = st.text_input("Enter your anime preferences eg. : light hearted anime with school settings")
if query:
    with st.spinner("Fetching recommendations for you....."):
        response = pipeline.recommend(query)
        st.markdown("### Recommendations")
        st.write(response)
```

**What each part does:**

1. **`st.set_page_config(page_title="Anime Recommender", layout="wide")`**:
   - Sets the browser tab title
   - `layout="wide"` uses the full browser width instead of Streamlit's default narrow center column. This gives recommendations more room to display.

2. **`load_dotenv()`**: Loads API keys from the `.env` file into environment variables.

3. **`@st.cache_resource` — The Critical Decorator:**
   ```python
   @st.cache_resource
   def init_pipeline():
       return AnimeRecommendationPipeline()
   ```
   - **Without this**, Streamlit would reinitialize the entire pipeline (load ChromaDB, download the embedding model, set up the RAG chain) on **every single user interaction** — because Streamlit reruns the entire script on every event
   - **With `@st.cache_resource`**, the pipeline is created **once** and cached in memory. Subsequent interactions reuse the cached instance
   - This is why you see the loading spinner only on first launch, not on every query

4. **`st.text_input(...)`**: Creates a text box where users type their preferences. The placeholder text gives an example of what kind of input works well.

5. **`st.spinner("Fetching recommendations...")`**: Shows a loading animation while the RAG chain processes the query. This is UX best practice — without it, the app appears frozen during the 2-5 second API call to Groq.

6. **`st.markdown("### Recommendations")` + `st.write(response)`**: Renders the LLM's response. Since the LLM returns numbered list with markdown formatting, `st.write()` renders it beautifully.

**UI Layout:**
```
┌─────────────────────────────────────────────────────────┐
│  🎌 Anime Recommender System                            │
│                                                         │
│  ┌───────────────────────────────────────────────────┐  │
│  │ Enter your anime preferences...                   │  │
│  └───────────────────────────────────────────────────┘  │
│                                                         │
│  ### Recommendations                                    │
│                                                         │
│  1. **Death Note** — A high school student discovers    │
│     a supernatural notebook that allows him to kill...  │
│     Why: Features intense psychological mind games...   │
│                                                         │
│  2. **Monster** — Dr. Kenzo Tenma, a brilliant...       │
│     Why: A dark, slow-burn thriller with complex...     │
│                                                         │
│  3. **Code Geass** — Lelouch, an exiled prince...       │
│     Why: Combines strategic battles with...             │
└─────────────────────────────────────────────────────────┘
```

---

## ⚙ Configuration & Environment Variables

**File:** `config/config.py`

```python
import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = "llama-3.1-8b-instant"
```

**Key design choice:** This is a flat module (not a class). Configuration values are module-level constants. You import them as:
```python
from config.config import GROQ_API_KEY, MODEL_NAME
```

**Environment variables you need** (create/edit the `.env` file in the project root):

```env
GROQ_API_KEY="gsk_your-groq-api-key-here"
HUGGINGFACEHUB_API_TOKEN="hf_your-token-here"
```

| Variable | Where to get it | What it's used for |
|----------|-----------------|---------------------|
| `GROQ_API_KEY` | [console.groq.com](https://console.groq.com) → API Keys → Create | Authenticates LLM calls to Groq's LLaMA 3.1 |
| `HUGGINGFACEHUB_API_TOKEN` | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) | Authenticates embedding model downloads (may not be strictly required for public models, but prevents rate limiting) |

**Hardcoded config:**
- `MODEL_NAME = "llama-3.1-8b-instant"` — Meta's LLaMA 3.1 served through Groq's inference API. The "instant" variant is optimized for low-latency on Groq hardware.

---

## 🛠 Utility Modules (Logging & Exception Handling)

### Logger (`utils/logger.py`)

```python
import logging
import os
from datetime import datetime

LOGS_DIR = "logs"
os.makedirs(LOGS_DIR, exist_ok=True)

LOG_FILE = os.path.join(LOGS_DIR, f"log_{datetime.now().strftime('%Y-%m-%d')}.log")

logging.basicConfig(
    filename=LOG_FILE,
    format='%(asctime)s - %(levelname)s - %(message)s',
    level=logging.INFO
)

def get_logger(name):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    return logger
```

- Creates a `logs/` directory if it doesn't exist
- Creates daily log files named like `log_2026-03-29.log`
- Log format: `2026-03-29 22:15:30,123 - INFO - Your message here`
- The `get_logger(name)` function returns a named logger so you can trace which module produced each log entry

**Usage in other modules:**
```python
from utils.logger import get_logger
logger = get_logger(__name__)
logger.info("Vector store loaded successfully")
```

### Custom Exception (`utils/custom_exception.py`)

```python
import sys

class CustomException(Exception):
    def __init__(self, message: str, error_detail: Exception = None):
        self.error_message = self.get_detailed_error_message(message, error_detail)
        super().__init__(self.error_message)

    @staticmethod
    def get_detailed_error_message(message, error_detail):
        _, _, exc_tb = sys.exc_info()
        file_name = exc_tb.tb_frame.f_code.co_filename if exc_tb else "Unknown File"
        line_number = exc_tb.tb_lineno if exc_tb else "Unknown Line"
        return f"{message} | Error: {error_detail} | File: {file_name} | Line: {line_number}"

    def __str__(self):
        return self.error_message
```

- Extends Python's built-in `Exception` class
- Automatically extracts the **exact file name** and **line number** where the error occurred using `sys.exc_info()`
- Produces detailed error messages like:
  ```
  Vector store connection failed | Error: FileNotFoundError | File: vector_store.py | Line: 31
  ```
- Makes debugging much faster compared to generic Python tracebacks

---

## 🚀 How to Run This Project Locally

### Prerequisites
- Python 3.10+
- A Groq API key (free tier available at [console.groq.com](https://console.groq.com))

### Step-by-step:

**1. Clone the repository:**
```bash
git clone https://github.com/codeWithOwaisAhmad/anime-rag-recommender.git
cd anime-rag-recommender
```

**2. Create and activate a virtual environment:**
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

**3. Install the project as an editable package:**
```bash
pip install -e .
```
This runs `setup.py`, which reads `requirements.txt` and installs all dependencies plus makes the `src`, `config`, `utils`, `app`, and `pipeline` packages importable. The `-e` flag means "editable" — code changes take effect immediately.

**4. Set up your API keys in `.env`:**
```env
GROQ_API_KEY="gsk_your-groq-api-key"
HUGGINGFACEHUB_API_TOKEN="hf_your-token"
```

**5. Run the Streamlit app:**
```bash
streamlit run app/app.py
```

**6. Open your browser:**
Streamlit will automatically open `http://localhost:8501`. Try queries like:
- *"I want a dark psychological thriller with mind games"*
- *"light hearted anime with school settings"*
- *"action anime with a clever protagonist who uses strategy"*
- *"romantic comedy set in high school"*
- *"intense sports anime with underdog story"*

> **Note:** The `chroma_db/` directory ships pre-built with the repo, so you don't need to run any data ingestion step. The vector store is ready to use immediately.

### (Optional) Rebuild the Vector Store from Scratch

If you want to re-process the data and re-embed everything:

```python
from src.data_loader import AnimeDataLoader
from src.vector_store import VectorStoreBuilder

# Step 1: Process the raw CSV
loader = AnimeDataLoader("data/anime_with_synopsis.csv", "data/anime_updated.csv")
processed_path = loader.load_and_process()

# Step 2: Build and save the vector store
builder = VectorStoreBuilder(processed_path, "chroma_db")
builder.build_and_save_vector_store()
```

---

## 🐳 Docker Containerization

**File:** `DockerFile`

```dockerfile
# Start from Python 3.10 slim image (smaller than full image)
FROM python:3.10-slim

# Prevent Python from writing .pyc cache files and buffer stdout
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Set /app as the working directory inside the container
WORKDIR /app

# Install system-level build dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy all project files into the container
COPY . .

# Install Python dependencies via setup.py
RUN pip install --no-cache-dir -e .

# Streamlit's default port
EXPOSE 8501

# Start the Streamlit application
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
```

**Key details:**

- **Port 8501** — Streamlit's default port (unlike Flask's 5000)
- **`--server.address=0.0.0.0`** — Listens on all interfaces (required for Docker port mapping to work)
- **`--server.headless=true`** — Prevents Streamlit from trying to open a browser inside the container (there's no GUI in a Docker container)
- **`--no-cache-dir`** — Keeps the Docker image smaller by not caching pip downloads
- **`build-essential`** — Required because some Python packages (sentence-transformers, chromadb) have C extensions that need compilation

**Build and run:**
```bash
# Build the Docker image
docker build -t llmops-app:latest .

# Run the container
docker run -p 8501:8501 \
  -e GROQ_API_KEY=your-key \
  -e HUGGINGFACEHUB_API_TOKEN=your-token \
  llmops-app:latest
```

Then visit `http://localhost:8501` in your browser.

---

## ☸ Kubernetes Deployment

**File:** `llmops-k8s.yaml`

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: llmops-app
  labels:
    app: llmops
spec:
  replicas: 1
  selector:
    matchLabels:
      app: llmops
  template:
    spec:
      containers:
      - name: llmops-container
        image: llmops-app:latest
        imagePullPolicy: IfNotPresent
        ports:
          - containerPort: 8501
        envFrom:
          - secretRef:
              name: llmops-secrets
---
apiVersion: v1
kind: Service
metadata:
  name: llmops-service
spec:
  type: LoadBalancer
  selector:
    app: llmops
  ports:
    - protocol: TCP
      port: 80
      targetPort: 8501
```

**What this manifest contains (2 resources):**

**1. Deployment:**
- Runs 1 replica of the `llmops-app:latest` Docker image
- `imagePullPolicy: IfNotPresent` — uses the local Docker image rather than pulling from a registry (useful for local Minikube testing)
- Container port: 8501 (Streamlit)
- `envFrom: secretRef: llmops-secrets` — pulls API keys from a Kubernetes Secret (not hardcoded)

**2. Service (LoadBalancer):**
- Exposes the app externally with a cloud-provisioned load balancer
- External port 80 → internal container port 8501
- Users access via `http://<external-ip>` (no port needed since it's port 80)

**Deploy to Kubernetes:**

```bash
# 1. Create the secret with your API keys
kubectl create secret generic llmops-secrets \
  --from-literal=GROQ_API_KEY=your-key \
  --from-literal=HUGGINGFACEHUB_API_TOKEN=your-token

# 2. Build the Docker image (if using Minikube, run inside Minikube's Docker)
eval $(minikube docker-env)
docker build -t llmops-app:latest .

# 3. Apply the deployment
kubectl apply -f llmops-k8s.yaml

# 4. Get the external URL
kubectl get service llmops-service
# or for Minikube:
minikube service llmops-service --url
```

---

## 🔄 How a User Query Flows Through the System

Let's trace a complete interaction: **User types: *"dark psychological anime with mind games"***

### 1. Streamlit Receives Input
- `st.text_input()` captures the query string
- The `if query:` block triggers
- A spinner appears: *"Fetching recommendations for you..."*

### 2. Pipeline Delegates to Recommender
- `pipeline.recommend("dark psychological anime with mind games")` is called
- This calls `self.recommender.get_recommendation(query)`

### 3. RAG Chain Stage 1 — Retrieval
- The query is embedded using `all-MiniLM-L6-v2` → produces a 384-dim vector
- ChromaDB performs cosine similarity search against all 269 anime vectors
- Returns the top-k most similar documents (e.g., Death Note's combined_info, Monster's combined_info, etc.)

### 4. RAG Chain Stage 2 — Prompt Assembly
- The retrieved documents fill the `{context}` placeholder
- The user's query fills the `{question}` placeholder
- The full prompt now reads something like:
  ```
  You are an expert anime recommender...
  
  Context:
  Title: Death Note Overview: Light Yagami is a genius who discovers...
  Title: Monster Overview: Dr. Kenzo Tenma, a brilliant neurosurgeon...
  Title: Psycho-Pass Overview: In the 22nd century, Japan has a system...
  
  User's question:
  dark psychological anime with mind games
  
  Your well-structured response:
  ```

### 5. RAG Chain Stage 3 — LLM Generation
- The formatted prompt is sent to Groq's LLaMA 3.1 8B Instant API
- The LLM generates a structured response with 3 recommendations, each with title, summary, and match explanation
- `temperature=0` ensures consistent, deterministic output

### 6. RAG Chain Stage 4 — Output Parsing
- `StrOutputParser()` extracts the raw text string from the LLM's response object

### 7. Streamlit Renders the Response
- The spinner disappears
- `st.markdown("### Recommendations")` adds a heading
- `st.write(response)` renders the LLM's numbered list with proper markdown formatting

---

## 💡 Key Design Decisions Explained

### Why RAG Instead of Fine-Tuning?

| Approach | What it requires | Downsides |
|----------|-----------------|-----------|
| **Fine-tuning** | GPU, training data, hours of training, costly | Model "memorizes" data — can't update without retraining |
| **RAG** | Vector database + prompt engineering | Retrieval adds latency, but knowledge is updatable |

RAG was chosen because:
- **No training needed** — you just embed the data and go
- **Easy to update** — add new anime to the CSV, re-embed, done
- **Grounded responses** — the LLM only answers based on retrieved data, reducing hallucination

### Why ChromaDB (Local) Instead of a Cloud Vector DB?

- **Zero setup friction** — no accounts, no cloud providers, no API keys for the vector store
- **Repo ships with pre-built database** — clone and run, literally
- **269 anime fit comfortably in local storage** (~2.8 MB SQLite + ~1.7 MB vectors)
- For a dataset this size, cloud vector databases would be overkill

### Why all-MiniLM-L6-v2 Instead of a Larger Model?

- **22M parameters** — runs fast on CPU without GPU
- **384 dimensions** — produces compact vectors, keeping ChromaDB small
- **Still top-tier** — ranks highly on the MTEB (Massive Text Embedding Benchmark) for its size class
- Perfect fit for a dataset of 269 documents — you don't need a 110M parameter model for this

### Why Temperature = 0?

Recommendation systems should be **deterministic**. If you ask for "dark psychological anime" twice, you should get the same recommendations. Setting temperature to 0 removes randomness from the LLM's generation, ensuring consistent results. This is unlike a chatbot where you might want varied responses.

### Why Streamlit Instead of Flask?

- **No frontend code needed** — Streamlit generates the entire UI from Python
- **Built-in widgets** — `st.text_input()`, `st.spinner()`, `st.write()` handle everything
- **`@st.cache_resource`** — native caching for expensive initializations
- **Hot reload** — changes to `app.py` reflect instantly in the browser
- **Tradeoff:** Less customizable than Flask+HTML. But for an ML demo, Streamlit is the industry standard.

---

## 📦 Package Setup

**File:** `setup.py`

```python
from setuptools import setup, find_packages

with open("requirements.txt") as f:
    requirements = f.read().splitlines()

setup(
    name="anime-rag-recommender",
    version="0.1",
    author="Owais",
    packages=find_packages(),
    install_requires=requirements,
)
```

- Makes the project installable via `pip install -e .`
- `find_packages()` automatically discovers all directories with `__init__.py` — that's `app/`, `src/`, `config/`, `utils/`, and `pipeline/`
- Reads `requirements.txt` to install all dependencies automatically

**Dependencies (`requirements.txt`):**

| Package | Purpose |
|---------|---------|
| `langchain` | Core RAG orchestration framework |
| `langchain_community` | Community integrations (ChromaDB, CSVLoader) |
| `langchain_groq` | Groq LLM provider integration |
| `langchain_huggingface` | HuggingFace embedding model integration |
| `chromadb` | Local vector database for storing and searching embeddings |
| `streamlit` | Web application framework |
| `pandas` | CSV reading and DataFrame operations |
| `python-dotenv` | Load `.env` files as environment variables |
| `sentence-transformers` | Underlying library for running embedding models locally |

---

## 📄 License

This project is licensed under the **MIT License** — you are free to use, modify, and distribute it.

---

> **You've now read the complete guide.** Every file, every function, every design decision has been explained. You should now be able to understand, modify, deploy, and extend this project with full confidence.