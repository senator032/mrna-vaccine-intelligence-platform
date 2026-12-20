# mRNA-VIP | Local applied AI case study

**Student engineering project — not clinical guidance.** No real patient use. This is not a Moderna or FDA system.

[Five-page PDF](PORTFOLIO.pdf) · [Portfolio](PORTFOLIO.md) · [Attention notebook](notebooks/02_attention_math.ipynb) · [Dashboard](outputs/figures/dashboard.png) · [Sample report](outputs/reports/P0174.md) · [EDA](notebooks/01_data_eda.ipynb)

## Reproduce from the project root (PowerShell, Python 3.12)

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python run.py
```

The first run on a new machine downloads sentence-transformers/all-MiniLM-L6-v2 and Qwen/Qwen2.5-0.5B-Instruct from Hugging Face. No key or paid API required. With both cached, set `$env:HF_HUB_OFFLINE='1'` to disable downloads. CPU only. Do not load joblib files from untrusted sources.

For individual stages use the same interpreter with src/risk_model.py then src/eda.py (week 1), src/attention.py (week 2), src/rag_index.py (week 3), src/report_generator.py then src/dashboard.py (week 4), then src/portfolio.py and python -m unittest discover. The runner stops on error. The index is regenerated locally; only timing, match counts and distances are appended to the local, Git-ignored metrics log. Only the selected model is serialized; evaluation reports are retained for all three candidates. Timings include inference, not model loading. The portfolio describes the supplied run.

## Sources and boundaries

The supplied CSV is copied intact into data; the reference DOCX paragraphs were exported in order to UTF-8 text. The handout is the specification, not part of the retrieval corpus. Literal “None” means no reaction history. Imputation and scaling use training records only. Identifiers never enter the estimator.

LangChain invokes a local Qwen model to generate all five JSON fields token by token. A grammar enforces the course policy, unit conversion, quoted evidence and allowed explanations. The model chooses grounded phrasing and citations, not independent clinical advice. Pydantic validates the raw result; malformed or unsupported content gets one retry. The field named FDA contains only course material.

The fictional exercise assumes a primary-series range comparison. A pass only echoes the existing candidate in mg (mcg divided by 1,000), never a newly selected dose. The course range is not a universal safety limit. Missing data, missing required evidence, unsupported ages, review flags or higher predicted risk cause deferral. The biomarker has no supplied normal range, so the program does not derive a medical cutoff. Never use these results to make a real decision.

### Query the course guide

After building the index, run:
```powershell
.venv/Scripts/python src/rag_index.py "What allergic reactions are contraindications?"
.venv/Scripts/python -m unittest discover -v
```
The command returns a source sentence or abstains. Four overlapping windows are ranked by Chroma. Cosine distance above 0.74 or sentence similarity below 0.32 produces no answer. These are heuristic cutoffs tested on a small set, not guarantees. To regenerate the five-page portfolio and render the review pages run src/portfolio.py and src/verify_pdf.py with the project interpreter.

## Accuracy optimization

Week 1 tests 66 model/encoding configurations at nine decision thresholds on the same 25 stratified validation folds (five repeats of five folds). Use the full runner above or run just the search with:

```powershell
.venv/Scripts/python src/optimize.py
```

[Validation leaderboard](outputs/validation.csv) contains all 594 combinations. Accuracy and positive F1 are fold means; fold_sd is the dispersion of fold accuracy, not a confidence interval. Brier score is mean squared probability error (lower is better). Every fold learns its own imputation and scaling. The ordered encoding assumes None < Mild < Moderate; alternatives use one-hot encoding.

The accuracy-only winner (ordered logistic C=0.01) scored 74.10% in validation but 71% on the benchmark and had worse probability error. After seeing that result, the revised search requires validation F1 and Brier score at least as good as the original logistic model, then sorts by accuracy, F1 and Brier. The training script compares that challenger against the course baselines, retaining the higher-F1 baseline unless the challenger improves F1 without losing accuracy. The 100-record benchmark has been used for selection; it is not an independent final estimate. Use new data for confirmation.
