"""RAG over data/books: ingest chunks into Chroma, retrieve top-k for a question.

Usage (run from this folder — paths below are relative):
  python3 main.py                 build the vector DB if missing, else load it
  python3 main.py "some question"  retrieve the top-k most similar chunks
"""
import argparse
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.embeddings import Embeddings
# Embeddings alternative (not used): OpenAIEmbeddings(base_url=..., api_key=..., model=...)
# for OpenAI-compatible gateways — generation/embeddings here use local Ollama (free).
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter  # not langchain.text_splitter (0.x, gone)

# --------------------------------------------------------------------- config
DATA_PATH = "data"  # any .md under data/ (recursively) is ingested; folder itself is untracked
CHROMA_PATH = "chroma"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 500
TOP_K = 5
MIN_SIMILARITY = 0.4  # cosine similarity floor (measured: good ~0.52, irrelevant ~0.22)
EMBED_MODEL = "embeddinggemma"
KEEP_ALIVE = 1800  # seconds; Ollama unloads idle models after ~5m by default


# ----------------------------------------------------------------- components
class BatchedEmbeddings(Embeddings):
    """Ollama's llama-server runner resets large embed batches
    (290x1000 chars fails, 200x1000 works) — send 100 texts per call."""

    def __init__(self, inner, batch_size=100):
        self.inner = inner
        self.batch_size = batch_size

    def embed_documents(self, texts):
        vectors = []
        for i in range(0, len(texts), self.batch_size):
            vectors.extend(self.inner.embed_documents(texts[i : i + self.batch_size]))
        return vectors

    def embed_query(self, text):
        return self.inner.embed_query(text)


embeddings = BatchedEmbeddings(OllamaEmbeddings(model=EMBED_MODEL, keep_alive=KEEP_ALIVE))

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    length_function=len,
    add_start_index=True,
)


# ---------------------------------------------------------------------- steps
def load_documents():
    loader = DirectoryLoader(
        DATA_PATH,
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()
    print(f"loaded {len(documents)} docs")  # verify — never trust an empty load
    return documents


def ingest():
    """Load → split → embed → save the vector DB (run when chroma/ is missing)."""
    documents = load_documents()
    chunks = splitter.split_documents(documents)
    print(f"{len(documents)} docs → {len(chunks)} chunks")  # verify
    db = Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=CHROMA_PATH,
        collection_metadata={"hnsw:space": "cosine"},  # scores become 1 - cosine_distance
    )
    print(f"stored {len(db.get()['ids'])} vectors")  # verify
    return db


def filter_hits(hits):
    """Keep hits with cosine similarity >= MIN_SIMILARITY (Chroma returns cosine distance)."""
    return [(doc, dist) for doc, dist in hits if (1.0 - dist) >= MIN_SIMILARITY]


def load_db():
    """Open the saved vectors — no re-embedding (delete chroma/ to force rebuild)."""
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    print(f"loaded {len(db.get()['ids'])} vectors from disk (ingest skipped)")
    return db


def query(question):
    """Embed the question only, return the top-k most similar stored chunks."""
    if not Path(CHROMA_PATH).exists():
        raise SystemExit(f"no database at ./{CHROMA_PATH}/ — build it first: python3 main.py")
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    hits = filter_hits(db.similarity_search_with_score(question, k=TOP_K))
    if not hits:
        print("No matching results found.")
        return []
    print(f"Q: {question}\n")
    for i, (doc, dist) in enumerate(hits, 1):
        snippet = doc.page_content.replace("\n", " ")[:160]
        source = Path(doc.metadata.get("source", "?")).name
        print(f"#{i}  sim={1.0 - dist:.3f}  ({source})")
        print(f"    {snippet}...\n")
    return hits


# ------------------------------------------------------------------------ CLI
def main():
    parser = argparse.ArgumentParser(
        description="RAG over data/books — no args: build/load the vector DB; "
        "with a question: retrieve top-k chunks"
    )
    parser.add_argument("question", nargs="?", help="question to retrieve chunks for")
    args = parser.parse_args()

    if args.question:
        query(args.question)  # retrieval only — generation comes later
    elif Path(CHROMA_PATH).exists():
        load_db()
    else:
        ingest()


if __name__ == "__main__":
    main()
