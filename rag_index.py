import os
import re
import json
from pathlib import Path
from typing import List, Dict

try:
    import chromadb
    from chromadb.config import Settings
except Exception:
    chromadb = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

BASE = Path(__file__).resolve().parent
COLLECTION_NAME = 'golden_docs'


class EmbeddingFn:
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        if SentenceTransformer is None:
            raise ImportError('sentence-transformers is required for embeddings')
        self.model = SentenceTransformer(model_name)

    def __call__(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, show_progress_bar=False, convert_to_numpy=False).tolist()


class RagIndexer:
    def __init__(self, persist_dir: Path = BASE / 'chroma_db'):
        if chromadb is None:
            raise ImportError('chromadb is required for RAG index')
        self.persist_dir = str(persist_dir)
        self.client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=self.persist_dir))
        self.embedding = EmbeddingFn()

    def build_from_md(self, md_path: Path):
        # parse golden_dataset.md into documents
        text = md_path.read_text(encoding='utf-8')
        blocks = re.split(r'^##\s*', text, flags=re.M)
        docs = []
        ids = []
        metadatas = []
        for block in blocks:
            block = block.strip()
            if not block or block.startswith('#'):
                continue
            lines = [l.strip() for l in block.splitlines() if l.strip()]
            header = lines[0]
            try:
                doc_id = int(header)
            except Exception:
                continue
            question = ''
            answer = ''
            for line in lines[1:]:
                if line.startswith('- Question:'):
                    question = line.replace('- Question:', '').strip()
                if line.startswith('- Standard Answer:'):
                    answer = line.replace('- Standard Answer:', '').strip()
            content = f'Question: {question}\nAnswer: {answer}'
            docs.append(content)
            ids.append(f'doc_{doc_id}')
            metadatas.append({'id': doc_id, 'question': question})

        collection = None
        if COLLECTION_NAME in [c.name for c in self.client.list_collections()]:
            collection = self.client.get_collection(COLLECTION_NAME)
        else:
            collection = self.client.create_collection(name=COLLECTION_NAME, embedding_function=self.embedding)

        # upsert to collection
        collection.add(documents=docs, ids=ids, metadatas=metadatas)
        self.client.persist()

    def retrieve(self, query: str, n: int = 3) -> List[Dict]:
        if COLLECTION_NAME not in [c.name for c in self.client.list_collections()]:
            return []
        collection = self.client.get_collection(COLLECTION_NAME, embedding_function=self.embedding)
        results = collection.query(query_texts=[query], n_results=n)
        out = []
        for doc, meta in zip(results['documents'][0], results['metadatas'][0]):
            out.append({'content': doc, 'metadata': meta})
        return out


def ensure_index(md_path: Path = BASE / 'golden_dataset.md'):
    idx = RagIndexer()
    idx.build_from_md(md_path)
    return idx


if __name__ == '__main__':
    ensure_index()
