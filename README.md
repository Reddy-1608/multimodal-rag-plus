# Multimodal RAG — text, tables and images, with exact table maths

[![tests](https://github.com/Reddy-1608/multimodal-rag-plus/actions/workflows/tests.yml/badge.svg)](https://github.com/Reddy-1608/multimodal-rag-plus/actions/workflows/tests.yml) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green) ![Runs offline](https://img.shields.io/badge/runs-offline%20%7C%20Ollama%20%7C%20OpenAI-8A2BE2) ![Multimodal](https://img.shields.io/badge/-Multimodal-informational) ![RAG](https://img.shields.io/badge/-RAG-informational) ![Vision](https://img.shields.io/badge/-Vision-informational)

Answers questions over PDFs that mix **text, tables and charts**. It extracts all three, captions images with a **vision model**, **routes** each question to the right modality, and answers numeric table questions with **deterministic pandas arithmetic** instead of trusting an LLM with maths.

## Highlights
- PDF parsing with pdfplumber: text chunks, tables → pandas DataFrames + markdown, embedded images → crops
- Image captioning with a vision model (Ollama `llava` or OpenAI `gpt-4o-mini`)
- Query router (text / table / image) feeding a modality-aware hybrid retriever
- Table questions computed exactly with pandas — no hallucinated arithmetic
- Evaluation of answer accuracy and routing accuracy per modality

## How it works
```
PDF -> pdfplumber: text chunks | tables -> DataFrame + markdown | images -> crop -> vision caption
question -> router (text / table / image) -> hybrid retrieval preferring that modality
         -> table question? pandas computes the answer : LLM answer with citations
```

**Tech stack:** Python · pdfplumber · pandas · NumPy / scikit-learn · vision LLM (llava / gpt-4o-mini) · ReportLab · Matplotlib · pytest

## Quickstart

```bash
git clone https://github.com/Reddy-1608/multimodal-rag-plus.git
cd multimodal-rag-plus
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1      macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # Windows: copy .env.example .env
```

Pick a backend in `.env` (read automatically by `llm.py`):

| `LLM_BACKEND` | What happens |
|---|---|
| `ollama` (default) | Free local model via [Ollama](https://ollama.com): `ollama pull llama3.2:3b` |
| `openai` | Any OpenAI-compatible API; set `OPENAI_API_KEY` in `.env` (never committed) |
| `mock` | No model: deterministic offline stand-in used by the tests and CI |

## Run
```bash
ollama pull llava && ollama pull llama3.2:3b        # or LLM_BACKEND=openai
python make_sample_pdf.py                           # fictional report with text, a table and a chart
python mmrag.py eval
python mmrag.py ask "Which region had the biggest revenue growth from 2025 to 2026?"
pytest -q
```

## Results
| Check | Result |
|---|---|
| Answer accuracy (text + table + image questions) | 6 / 6 |
| Routing accuracy | 6 / 6 |

*Pipeline check on the bundled sample report, using stored captions for the chart. Next: real vision-model captions and a
larger, harder question set.*

> CI runs the full test suite in offline mode on every push. Numbers above are pipeline checks on small bundled datasets,
> not claims about model quality on real-world data.

## Project structure
| Path | Purpose |
|---|---|
| `mmrag.py` | Parser, router, retrieval, pandas table maths, evaluation |
| `make_sample_pdf.py` | Generates the sample PDF |
| `ragcore.py` | Shared retrieval core |
| `llm.py` | Backend-agnostic LLM client |
| `data/docs/` | Sample report, chart and captions |
| `tests/` | pytest suite |

## Next steps
- Compare llava vs. gpt-4o-mini captions on chart-reading accuracy
- Handle borderless tables with text-based extraction strategies
- Add per-modality failure analysis to the evaluation

## Engineering notes
- **Zero-dependency LLM client** (`llm.py`, standard library only): one interface for Ollama / OpenAI / mock, reads `.env`,
  retries with back-off, clear error messages when the model server is down, and per-run stats (calls, words, seconds).
- **Tested and reproducible:** `pytest` suite runs on every push via GitHub Actions (Python 3.10 and 3.12) in offline mode,
  so the pipeline is verified without API keys or a GPU.
- **Secrets stay out of git:** `.env`, virtual environments and generated outputs are ignored.

## Credit
Inspired by the learning path in [techwithprateek/agenticai-projects](https://github.com/techwithprateek/agenticai-projects).
This repository is my own re-implementation, extended with a modality router, deterministic table arithmetic and per-modality evaluation. Sample data is fictional.

## Author
**Manjunath Reddy Aenugu** · MSc Artificial Intelligence with Industry, University of Leicester
[LinkedIn](https://www.linkedin.com/in/manjunathreddya) · [GitHub](https://github.com/Reddy-1608)

## License
MIT — see [LICENSE](LICENSE).
