# mRNA-VIP • engineering portfolio

**Student project only. Not clinical guidance.**

## Executive summary
This local pipeline compares two classifiers on 500 course records, visualizes a small attention calculation and retrieves evidence from a four-section teaching guide. It demonstrates how to keep a statistical prediction separate from a decision. The chosen classifier missed 16 of 49 positive examples. A report therefore shows the score and a source quotation without asserting that the person is cleared.

## Architecture
```text
CSV → training-only preprocessing → logistic / forest → held-out scores ─┬→ ROC
                                                                       ↓
Guide → overlapping text → MiniLM → Chroma → ranked excerpts → Qwen JSON
                                                                  ↓
                                                        Pydantic → JSON + MD
Sequence → embeddings → Q/K/V → attention matrix ──┐
ROC + measured query and generation times ──────────┴→ dashboard
```
The random attention demonstration does not feed the risk score. The two inputs have no supplied patient-to-sequence linkage.

## 1 • Risk classification
The stratified split reserves 100 rows, including 49 positives. The training pipeline fills missing biomarkers with the training median and missing histories with the most frequent category, scales three continuous variables and one-hot encodes reaction history. See the [exploratory notebook](notebooks/01_data_eda.ipynb).

|Model|Positive precision|Recall|F1|Accuracy|TN / FP / FN / TP|
|---|---:|---:|---:|---:|---|
|Logistic regression|.733|.673|.702|.720|39 / 12 / 16 / 33|
|Random forest|.640|.653|.646|.650|33 / 18 / 17 / 32|

Logistic regression won on positive-class F1. It found one more positive and produced six fewer false alarms. A simple additive boundary may generalize better with only 400 training examples, although this split alone cannot establish the cause. Selecting on the test set as requested also makes the result less independent than a separately reserved evaluation.

![Logistic confusion matrix](outputs/figures/Logistic.png)

### Optimization follow-up

The [594-row search](outputs/validation.csv) covered 66 configurations and nine thresholds across 25 shared folds. Models included nonlinear kernels, interactions, splines, tree ensembles and probability blends. Validation improved from 73.20% to 74.10% at the accuracy peak, but that model scored 71% on the original benchmark. Its Brier score also rose from 0.1761 to 0.1978 (worse).

Requiring no regression in validation probability error or F1 selected ordered logistic regression (C=0.2, threshold 0.50). It improved validation accuracy to 73.50%, F1 to 0.7227 and Brier to 0.1751. The [challenger](outputs/figures/Optimized.txt) tied the original 72% accuracy and 0.7021 F1. The original remains the default. Repeated folds reuse records, and the benchmark influenced the selection process; neither result proves a gain on unseen data.

## 2 • Reading the attention map
![Attention](outputs/figures/attention_heatmap.png)

Each row starts with an eight-number vector representing one base. Multiplying that vector by three different matrices gives a query, a key and a value. The query describes what the row looks for. The key describes what each column offers for comparison. The value contains the information that will actually be blended into the output.

For each query, we take its dot product with every key and divide by the square root of eight. This keeps larger projections from making the distribution unnecessarily sharp. Subtracting the row maximum before exponentiation prevents overflow without changing the proportions. Dividing by the row total then gives weights that sum to one. A weighted average of the values produces the output at that position.

In this run, A, C and U queries give their largest individual weights to A positions, while G favors C. Repeated letters form identical stripes because the model has no position information. Random initialization determines the pattern; no training or experimental evidence supports a biological interpretation. A useful check is to permute the input: the rows and columns move with their letters rather than learning a new relationship.

## 3 • Evidence retrieval
LangChain creates four windows of 349, 353, 351 and 346 MiniLM tokens with approximately 50 shared tokens and whole-word boundaries. Balancing the windows avoids a very short final fragment. The encoder pools spans of at most 200 tokens to avoid truncation. Chroma ranks the stored vectors by cosine distance. A separate report process reloads the collection without re-embedding the guide.

[Full queries, top chunks and timings](outputs/retrieval.md)

|Question topic|Relevant text in first result|
|---|---|
|Refrigeration|“Product must never be refrozen once thawed.”|
|Transport|“Deviations lasting longer than 1 hour require the batch to be quarantined pending quality review.”|
|Pediatric dosing|“Ages 5 to 11 years: intermediate pediatric dose tier, generally half the standard adult dose.”|
|Allergy|“Known severe allergic reaction”|
|Event reporting|“must be documented within 24 hours of occurrence”|

The football question originally returned a storage passage because nearest-neighbor search always has a best match. The revised distance filter rejects that question. It still needs evaluation on more unrelated examples. Default retrieval returns three of the four windows.

## 4 • One validated output

```json
{
  "Eligible_For_Vaccine": false,
  "Recommended_Dose_mg": 0.0,
  "Reasoning_Steps": [
    "Model: higher risk; class 1 probability 0.955.",
    "Age: 67.",
    "Condition count: 3.",
    "The 120.4 mcg candidate is outside the 25-100 mcg reference interval.",
    "Outside the retrieved exercise range; no amount issued."
  ],
  "FDA_Safety_Warnings_Cited": [
    "Doses above 100 micrograms are considered high-reactogenicity doses and require secondary clinician review before administration."
  ],
  "Disclaimer": "Student engineering project output — not real clinical guidance."
}
```

The first line of reasoning comes from the serialized estimator on P0174. The quotation comes from the course guide, not a verified FDA source. Qwen emits the entire JSON through LangChain. The prompt contains only risk-model facts and retrieved sentences. The local decoder can choose either outcome, select evidence and compare the candidate with the reference interval. The separate verifier may block a pass, but never turns an abstention into a pass. The application checks the raw response and retries malformed output once. The example exceeds the exercise range, not an established universal limit. Passing cases only echo the existing candidate converted to mg. No real-world eligibility is inferred.

## Dashboard
![Three-panel dashboard](outputs/figures/dashboard.png)

The ROC traces the trade-off between detecting positives and raising false alarms as the cutoff changes. The heatmap uses the saved attention matrix. The bars average five local runs including first-inference overhead, excluding model loading.

## Limitations and future work
1. Repeat the entire selection procedure inside nested cross-validation and evaluate calibration on untouched data before interpreting scores as probabilities.
2. Compare section-aware retrieval against token windows using annotated questions and abstention tests.
3. The generator is limited to grounded wording and evidence choices. Measure quotation relevance with blinded reviewers and test rejection of unsupported statements.
4. Five latency samples cannot characterize tail behavior. Separate warm-up and measure percentiles over repeated runs.

## Reproduction
From a clean checkout with Python 3.12, run these PowerShell commands from the repository root. See [setup notes](README.md) for model caching.
```powershell
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install -r requirements.lock
.venv/Scripts/python run.py
```
