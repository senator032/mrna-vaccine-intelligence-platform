# mRNA-VIP | Local applied AI case study

**Student engineering project — not clinical guidance.** No real patient use. This is not a Moderna or FDA system.

[Portfolio](PORTFOLIO.md) · [Dashboard](outputs/figures/dashboard.png) · [Sample report](outputs/reports/P0174.md) · [EDA](notebooks/01_data_eda.ipynb)

## Reproduce from the project root (PowerShell, Python 3.12)

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python run.py
```

The included environment is already installed on the original machine. The first run on a new machine downloads sentence-transformers/all-MiniLM-L6-v2 and google/flan-t5-base from Hugging Face. No key or paid API required. With both cached, set `$env:HF_HUB_OFFLINE='1'` to disable downloads. CPU only. Do not load joblib files from untrusted sources.

For individual stages use the same interpreter with src/risk_model.py then src/eda.py (week 1), src/attention.py (week 2), src/rag_index.py (week 3), src/report_generator.py then src/dashboard.py (week 4), and test_project.py. The runner stops on error. The index is regenerated locally; query history appends to outputs/queries.jsonl. Timings include inference, not model loading. The portfolio describes the supplied run.

## Sources and boundaries

The supplied CSV is copied intact into data; the reference DOCX paragraphs were exported in order to UTF-8 text. The handout is the specification, not part of the retrieval corpus. Literal “None” means no reaction history. Imputation and scaling use training records only. Identifiers never enter the estimator.

The local LangChain runnable uses FLAN-T5 to select a citation from constrained JSON alternatives, **not** to author free-form medical decisions. Eligibility defaults to false (undetermined), and 0 mg means no recommendation. The required FDA field contains only course quotations. The supplied material does not establish individual clearance or a universal safe ceiling. No cloud deployment or external reporting is configured.
