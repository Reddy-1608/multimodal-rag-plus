import os, sys, subprocess
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)
os.environ["LLM_BACKEND"] = "mock"
import pandas as pd
from mmrag import table_answer, route

def test_table_maths():
    df = pd.DataFrame([["UK", "820", "1100"], ["India", "210", "520"]], columns=["Region", "2025", "2026"])
    assert table_answer("Which region had the biggest growth?", df).startswith("India")

def test_router():
    assert route("What does the chart show about users?") == "image" and route("Who founded it?") == "text"

def test_end_to_end():
    subprocess.run([sys.executable, "make_sample_pdf.py"], check=True)
    from mmrag import MMRAG
    rag = MMRAG()
    assert "India" in rag.ask("Which region had the biggest revenue growth from 2025 to 2026?")["answer"]
    assert any(c["modality"] == "image" for c in rag.store.chunks)
