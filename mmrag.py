"""Multimodal RAG: text + tables + images from PDFs, a query router, and table arithmetic with pandas.
   python make_sample_pdf.py
   python mmrag.py ask "Which region had the biggest revenue growth from 2025 to 2026?"
   python mmrag.py eval"""
import base64, glob, json, os, re, sys
import pandas as pd
import pdfplumber
from llm import LLM
from ragcore import VectorStore, chunk_text, format_context

MOCK = lambda: os.getenv("LLM_BACKEND", "ollama") == "mock"


def caption_image(path):
    """Vision model caption: Ollama llava / OpenAI gpt-4o-mini. Mock: uses captions file shipped with the sample."""
    if MOCK():
        caps = json.load(open(os.path.join(os.path.dirname(path), "image_captions_mock.json")))
        return caps.get(os.path.basename(path), "an image")
    b64 = base64.b64encode(open(path, "rb").read()).decode()
    if os.getenv("LLM_BACKEND", "ollama") == "ollama":
        llm = LLM(model=os.getenv("VISION_MODEL", "llava"))
        import urllib.request
        payload = {"model": llm.model, "stream": False, "messages": [{"role": "user", "content": "Describe this chart or image "
                   "precisely, including all numbers.", "images": [b64]}]}
        req = urllib.request.Request(os.getenv("OLLAMA_BASE_URL", "http://localhost:11434") + "/api/chat",
                                     data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=300).read())["message"]["content"]
    llm = LLM(model=os.getenv("VISION_MODEL", "gpt-4o-mini"))
    return llm.chat([{"role": "user", "content": [{"type": "text", "text": "Describe this image precisely with all numbers."},
                                                  {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}])


def parse_pdf(path, image_dir="data/extracted"):
    os.makedirs(image_dir, exist_ok=True); chunks, tables = [], []
    with pdfplumber.open(path) as pdf:
        for pno, page in enumerate(pdf.pages, 1):
            for i, c in enumerate(chunk_text(page.extract_text() or "", 400, 60)):
                chunks.append({"id": f"text-p{pno}-{i}", "source": f"{os.path.basename(path)} p{pno}", "modality": "text", "text": c})
            for t_i, t in enumerate(page.extract_tables()):
                df = pd.DataFrame(t[1:], columns=t[0]); tables.append(df)
                chunks.append({"id": f"table-p{pno}-{t_i}", "source": f"{os.path.basename(path)} p{pno} table {t_i+1}",
                               "modality": "table", "text": "Table: " + df.to_markdown(index=False), "table_index": len(tables) - 1})
            for im_i, im in enumerate(page.images):
                crop = page.crop((im["x0"], im["top"], im["x1"], im["bottom"])).to_image(resolution=150)
                ip = os.path.join(image_dir, f"p{pno}_img{im_i}.png"); crop.save(ip)
                sidecar = glob.glob(os.path.join(os.path.dirname(path), "*.png"))
                cap = caption_image(sidecar[0] if MOCK() and sidecar else ip)
                chunks.append({"id": f"image-p{pno}-{im_i}", "source": f"{os.path.basename(path)} p{pno} image {im_i+1}",
                               "modality": "image", "text": "Image: " + cap, "path": ip})
    return chunks, tables


def route(q):
    ql = q.lower()
    if any(w in ql for w in ["chart", "graph", "image", "picture", "users", "trend"]):
        return "image"
    if any(w in ql for w in ["revenue", "region", "table", "growth", "highest", "lowest", "total", "sum", "average"]):
        return "table"
    return "text"


def table_answer(q, df):
    """Deterministic arithmetic for common table questions (LLMs are unreliable at maths)."""
    d = df.copy(); num = [c for c in d.columns[1:]]
    for c in num:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    ql = q.lower()
    if "growth" in ql and len(num) >= 2:
        d["growth"] = d[num[-1]] - d[num[-2]]; r = d.loc[d["growth"].idxmax()]
        return f"{r.iloc[0]} had the biggest growth: +{r['growth']:.0f} ({num[-2]} {r[num[-2]]:.0f} -> {num[-1]} {r[num[-1]]:.0f})."
    if "total" in ql or "sum" in ql:
        col = num[-1]; return f"Total {col}: {d[col].sum():.0f}."
    if "highest" in ql:
        col = num[-1]; r = d.loc[d[col].idxmax()]; return f"{r.iloc[0]} is highest in {col} with {r[col]:.0f}."
    return None


class MMRAG:
    def __init__(self, folder="data/docs"):
        chunks, self.tables = [], []
        for p in glob.glob(os.path.join(folder, "*.pdf")):
            c, t = parse_pdf(p); off = len(self.tables)
            for x in c:
                if "table_index" in x: x["table_index"] += off
            chunks += c; self.tables += t
        self.store = VectorStore().add(chunks)

    def ask(self, q, k=3):
        mod = route(q); hits = self.store.search(q, k=8)
        hits = sorted(hits, key=lambda h: h["modality"] != mod)[:k]          # prefer the routed modality
        if mod == "table":
            t = next((h for h in hits if h["modality"] == "table"), None)
            if t and (ans := table_answer(q, self.tables[t["table_index"]])):
                return {"answer": ans, "route": mod, "sources": [t["source"]]}
        if MOCK():
            ans = hits[0]["text"][:300]
        else:
            ans = LLM().ask(f"Answer using only the context (text, tables and image descriptions). Cite [n].\n"
                            f"{format_context(hits)}\n\nQuestion: {q}")
        return {"answer": ans, "route": mod, "sources": [h["source"] for h in hits]}


EVAL = [("Which region had the biggest revenue growth from 2025 to 2026?", "India", "table"),
        ("What was total revenue in 2026?", "2570", "table"),
        ("How many active users were there in 2026 according to the chart?", "30", "image"),
        ("How many people does NovaApp employ?", "140", "text"),
        ("Where did the company open an office in 2026?", "Leicester", "text"),
        ("By how much did churn fall?", "6", "text")]

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "eval"
    rag = MMRAG()
    if cmd == "ask":
        print(rag.ask(sys.argv[2]))
    else:
        ok = routed = 0
        for q, a, m in EVAL:
            r = rag.ask(q); ok += a.lower() in r["answer"].lower(); routed += r["route"] == m
            print(f"[{r['route']}] {q} -> {r['answer'][:110]}")
        print(f"\nAnswer accuracy {ok}/{len(EVAL)}, routing accuracy {routed}/{len(EVAL)}")
