"""Minimal RAG core written from scratch: load -> chunk -> embed -> store -> retrieve (dense, sparse or hybrid).
Embeddings: sentence-transformers (all-MiniLM-L6-v2) if installed, otherwise TF-IDF (no download, works offline)."""
import glob, json, os, re
import numpy as np


# ---------------- loading
def load_documents(folder):
    docs = []
    for path in sorted(glob.glob(os.path.join(folder, "**", "*"), recursive=True)):
        ext = os.path.splitext(path)[1].lower()
        if ext in (".txt", ".md"):
            docs.append({"source": os.path.basename(path), "text": open(path, encoding="utf-8", errors="ignore").read()})
        elif ext == ".pdf":
            try:
                from pypdf import PdfReader
                for i, page in enumerate(PdfReader(path).pages):
                    docs.append({"source": f"{os.path.basename(path)}#p{i+1}", "text": page.extract_text() or ""})
            except ImportError:
                print("pip install pypdf to read PDFs; skipping", path)
    return docs


# ---------------- chunking
def chunk_text(text, size=500, overlap=80):
    """Split on paragraphs/sentences, then pack into ~size-character chunks with overlap."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n{2,}", text) if p.strip()]
    chunks, cur = [], ""
    for p in parts:
        if len(cur) + len(p) + 1 > size and cur:
            chunks.append(cur.strip()); cur = cur[-overlap:] + " " + p
        else:
            cur += " " + p
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def chunk_documents(docs, size=500, overlap=80):
    out = []
    for d in docs:
        for i, c in enumerate(chunk_text(d["text"], size, overlap)):
            out.append({"id": f"{d['source']}::{i}", "source": d["source"], "text": c})
    return out


# ---------------- embedding
class Embedder:
    def __init__(self, kind="auto"):
        self.kind = kind
        if kind in ("auto", "minilm"):
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer("all-MiniLM-L6-v2"); self.kind = "minilm"; return
            except Exception:
                if kind == "minilm":
                    raise
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.model = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english"); self.kind = "tfidf"
        self.fitted = False

    def fit(self, texts):
        if self.kind == "tfidf":
            self.model.fit(texts); self.fitted = True
        return self

    def encode(self, texts):
        if self.kind == "minilm":
            return np.asarray(self.model.encode(texts, normalize_embeddings=True))
        v = self.model.transform(texts).toarray()
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


# ---------------- vector store + retrieval
class VectorStore:
    def __init__(self, embedder=None):
        self.emb = embedder or Embedder(); self.chunks, self.M = [], None
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.sparse = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")

    def add(self, chunks):
        self.chunks += chunks; texts = [c["text"] for c in self.chunks]
        self.emb.fit(texts); self.M = self.emb.encode(texts)
        self.S = self.sparse.fit_transform(texts)
        return self

    def search(self, query, k=4, mode="hybrid", alpha=0.5):
        dense = self.M @ self.emb.encode([query])[0]
        sp = (self.S @ self.sparse.transform([query]).T).toarray().ravel()
        norm = lambda x: (x - x.min()) / (x.max() - x.min() + 1e-9)
        score = {"dense": dense, "sparse": sp, "hybrid": alpha * norm(dense) + (1 - alpha) * norm(sp)}[mode]
        idx = np.argsort(-score)[:k]
        return [{**self.chunks[i], "score": float(score[i])} for i in idx]

    def save(self, path):
        json.dump(self.chunks, open(path, "w"))

    @staticmethod
    def load(path, embedder=None):
        return VectorStore(embedder).add(json.load(open(path)))


def format_context(hits):
    return "\n\n".join(f"[{i+1}] (source: {h['source']}) {h['text']}" for i, h in enumerate(hits))


def support_score(answer, hits):
    """Crude faithfulness: share of answer sentences whose content words mostly appear in the retrieved context."""
    ctx = set(re.findall(r"[a-z0-9]+", " ".join(h["text"] for h in hits).lower()))
    sents = [s for s in re.split(r"(?<=[.!?])\s+", answer) if len(s.split()) > 3]
    if not sents:
        return 1.0
    ok = 0
    for s in sents:
        words = [w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 3]
        ok += (sum(w in ctx for w in words) / max(1, len(words))) >= 0.6
    return ok / len(sents)
