# ICD Code Dataset Synthesis Pipeline

## Overview

This pipeline builds a single unified dataset mapping prescription information
(medication, chief complaint, duration) to ICD-10-CM codes. It is designed to
train a model that receives OCR-extracted prescription text and predicts the
correct ICD-10-CM codes.

Sources are treated in quality tiers — not as equals — because their label
reliability differs significantly. The final output is one Parquet file with
provenance metadata that lets training filter by trust level.

---

## Architecture

```
Raw Sources
    │
    ├── NHANES RXQ_RX (high_trust) ── direct ICD-10-CM codes on drug records
    ├── UCI Drug Review (weak)      ── condition text → NLM API → ICD-10-CM
    ├── FDA FAERS (weak)            ── indication text → NLM API → ICD-10-CM
    └── ICD-10-CM official files    ── validation + canonical descriptions
    │
    ▼
Per-source extraction + normalization
    │
    ▼
NLM Clinical Tables API (with sqlite cache)
RxNorm API (with sqlite cache)
    │
    ▼
Merge → quality filter → per-code cap → near-exact dedup → split
    │
    ▼
data/processed/
    unified_icd_dataset.parquet   (all tiers, supervision_type column)
    train.parquet / valid.parquet / test.parquet
```

---

## Corrections from Original Plan

The following changes were made to the original plan before implementation.

### 1. RxNorm normalization is mandatory in v1

**Original plan:** "optionally normalize with RxNorm later"

**Problem:** `metformin`, `metformin hcl`, `metformin 500mg`, and
`METFORMIN HCL 500MG TAB` all refer to the same drug. Without normalization,
deduplication misses most real duplicates and inflates apparent dataset size.

**Fix:** `normalize.py` calls the NLM RxNorm API
(`rxnav.nlm.nih.gov/REST/rxcui.json?name={name}&search=2`) for every unique
drug name and stores the result in a local sqlite cache. The preferred RxNorm
name becomes `medication_text`; the original string is preserved in
`raw_medication_text`.

---

### 2. FAERS polypharmacy is resolved via drug_seq join

**Original plan:** "join by report identifiers" — which creates false drug→ICD
pairs in multi-drug reports.

**Problem:** FAERS reports list multiple drugs and multiple indications per
report. A naive join on `primaryid` alone crosses unrelated drugs with
unrelated indications.

**Fix:** The FAERS DRUG and INDI tables share a `drug_seq` / `indi_drug_seq`
field that explicitly links each indication to its specific drug. Join on:

```
DRUG.primaryid == INDI.primaryid
AND DRUG.drug_seq == INDI.indi_drug_seq
```

This resolves polypharmacy correctly. No need to restrict to single-drug
reports.

---

### 3. FAERS scope restricted to 2022–2024

**Original plan:** no scope defined — processing all 20 years of FAERS.

**Problem:** Processing 2004–present is computationally wasteful for v1 and
includes outdated drug naming conventions and indication terminology.

**Fix:** `config.py` sets `FAERS_YEARS = [2022, 2023, 2024]`. This covers
~12 quarterly files and still yields several hundred thousand drug-indication
pairs.

---

### 4. Per-ICD-code row cap applied at merge

**Original plan:** no mention of class balance handling.

**Problem:** The merged dataset will be heavily skewed toward ~20 conditions
(diabetes, hypertension, depression, GERD, etc.). A model trained on this
distribution will predict the top 20 codes for most inputs.

**Fix:** `merge.py` applies `MAX_ROWS_PER_ICD_CODE = 500` after deduplication.
When a code exceeds the cap, `high_trust` rows are kept before `weak`, and
rows are sampled deterministically (fixed random seed) so the cap is
reproducible.

---

### 5. Deduplication targets exact duplicates only — complaint and duration signal is preserved

**Original plan:** deduplicate on `(medication_text, icd_10_code)` cross-source,
keeping only the highest-quality row per pair.

**Problem:** This collapses rows that share the same drug and ICD code but have
different complaints, wording, or durations into a single survivor. That discards
exactly the contextual signal the model is supposed to learn from and reduces the
dataset to a near-medication→ICD lookup table.

**Fix:** Deduplication is near-exact only. Two rows are considered duplicates
only when `(medication_text, chief_complaint_text, icd_10_code)` are all
identical (after normalization). Rows that share a drug-code pair but differ in
complaint text or duration both survive as distinct training examples.

The split key is `(medication_text, icd_10_code)` to prevent leakage across
splits, but multiple rows with the same key are assigned to the same split
together — they are not collapsed.

---

### 6. UCI/FAERS rows are weak supervision only — not direct classification labels

**Original plan:** UCI and FAERS rows labelled `silver` are treated as
supervised training labels on par with NHANES, just with lower confidence.

**Problem:** The NLM text search path (MedDRA term or consumer string →
token-overlap → ICD-10-CM code) is not a trustworthy supervision path for
full-code labels. MedDRA and ICD-10-CM are different vocabularies with
different granularity — a MedDRA Preferred Term does not map 1:1 to one
ICD-10-CM code. Consumer strings like "Birth Control" or "Weight Loss" map to
multiple valid codes with no principled way to pick one. Treating these as
strong supervised labels introduces systematic label noise.

**Fix:** A `supervision_type` column is added to the schema. NHANES rows are
`strong` supervision. UCI and FAERS rows are `weak` supervision. The training
pipeline should treat these differently:
- Use `strong` rows as direct classification labels
- Use `weak` rows only for candidate generation, retrieval pre-training,
  or noise-robust training methods (e.g. label smoothing, noise-aware loss)
- Evaluation metrics should be reported on `strong`-only test rows

---

### 7. NHANES tier renamed from "gold" to "high_trust"

**Original plan:** NHANES rows labelled `gold`.

**Problem:** "Gold" implies clinical ground truth (chart-coded encounter
diagnoses). NHANES reasons-for-use are participant-reported and then coded
by NCHS for release — substantially better than NLM text search, but not
the same as a clinician assigning a diagnosis code at an encounter. Calling
it "gold" overstates the source's authority.

**Fix:** Tier renamed to `high_trust`. The distinction matters if future
versions add chart-coded sources (e.g. MIMIC via PhysioNet credentialing),
which would be the actual gold tier.

---

### 8. UCI dataset: use ID 462 (Drugs.com), not ID 461 (DrugLib.com)

**Original plan:** UCI dataset referenced without distinguishing the two
published UCI drug review datasets.

**Problem:** UCI hosts two related datasets:
- **ID 461** — DrugLib.com scrape. Schema: `urlDrugName`, `benefitsReview`,
  `commentsReview`, `sideEffectsReview`, etc. No clean `condition` field.
- **ID 462** — Drugs.com scrape. Schema: `drugName`, `condition`, `review`,
  `rating`, `date`, `usefulCount`. Files: `drugsComTrain.tsv`,
  `drugsComTest.tsv` (tab-separated).

The `condition` field used by this pipeline only exists in ID 462. Using ID 461
would cause the parser to silently fail or ingest the wrong schema.

**Fix:** `config.py` and `download.py` explicitly target ID 462. The parser
expects tab-separated files with the `drugName` and `condition` columns.
The download URL is pinned to:
```
https://archive.ics.uci.edu/static/public/462/drug+review+dataset+drugs+com.zip
```

---

### 9. Multi-label claim removed — dataset is single-label by design

**Original plan:** modeling notes claimed suitability for "multi-label
ICD-10-CM prediction."

**Problem:** Every row has exactly one `icd_10_code`. NHANES is unpivoted into
one row per reason. The split groups on `(medication_text, icd_10_code)`. This
is a single-label-per-row design. Claiming multi-label suitability is
inaccurate without an encounter-level representation that groups all conditions
for a patient visit into a set-valued target.

**Fix:** Modeling notes are updated to accurately describe this as a
single-label weak supervision dataset. A path to multi-label is described
separately as a future extension.

---

## Final Schema

| column | type | notes |
|--------|------|-------|
| `sample_id` | string | globally unique — `{source}_{cycle_or_quarter}_{row_hash}` |
| `source` | string | `nhanes`, `uci`, `faers` |
| `source_record_id` | string | original row key from source file |
| `medication_text` | string | RxNorm preferred name (normalized) |
| `raw_medication_text` | string | original string before normalization |
| `chief_complaint_text` | string | normalized complaint/indication/condition text |
| `raw_condition_text` | string | original string before normalization |
| `duration_days` | int (nullable) | numeric when source provides it; null otherwise |
| `icd_10_code` | string | validated ICD-10-CM code, uppercase, full precision |
| `icd_10_description` | string | canonical description from official ICD-10-CM file |
| `label_quality` | string | `high_trust`, `weak` |
| `supervision_type` | string | `strong` (NHANES) or `weak` (UCI, FAERS) — governs how rows are used in training |
| `mapping_method` | string | `direct`, `nlm_exact`, `nlm_fuzzy` |
| `mapping_confidence` | float | 0.0–1.0; `high_trust` rows always 1.0 |
| `split` | string | `train`, `valid`, `test` |

---

## Data Sources

### NHANES RXQ_RX — high_trust / strong supervision

Participant-reported reason for taking each medication, coded to ICD-10-CM by
NCHS for release. The only source in this pipeline where the ICD code is
already attached to the drug at record level — no text search or crosswalk
needed.

Note on trust level: reasons-for-use are self-reported by survey participants
and then NCHS-coded, not clinician-assigned encounter diagnoses. This makes
NHANES substantially more reliable than any NLM text-search path, but not
equivalent to chart-coded clinical data. Tier is `high_trust`, not "gold."

Each NHANES row expands to up to 3 training rows (one per non-null ICD reason).

| Field | Column |
|-------|--------|
| Drug name | `RXDDRUG` |
| Duration | `RXDDAYS` |
| ICD-10 code (up to 3) | `RXDRSC1`, `RXDRSC2`, `RXDRSC3` |
| ICD-10 description (up to 3) | `RXDRSD1`, `RXDRSD2`, `RXDRSD3` |

Survey cycles used:
- 2013–2014: `RXQ_RX_H.XPT`
- 2015–2016: `RXQ_RX_I.XPT`
- 2017–2018: `RXQ_RX_J.XPT`
- 2017–2020: `P_RXQ_RX.XPT`

URLs:
```
https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/RXQ_RX_H.XPT
https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/RXQ_RX_I.XPT
https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/RXQ_RX_J.XPT
https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2020/DataFiles/P_RXQ_RX.XPT
```

Quality: `high_trust` | Supervision: `strong` | Mapping method: `direct` | Confidence: `1.0`

---

### UCI Drug Review — weak supervision only

**Important:** Use UCI dataset ID 462 (Drugs.com scrape), NOT ID 461
(DrugLib.com scrape). These are two different datasets on the UCI repository.
ID 461 has a completely different schema (`urlDrugName`, `benefitsReview`,
`commentsReview`) with no usable `condition` field. Using ID 461 will either
fail or silently ingest the wrong data.

ID 462 schema (tab-separated files `drugsComTrain.tsv` / `drugsComTest.tsv`):

| Column | Type | Notes |
|--------|------|-------|
| `drugName` | string | drug name as listed on Drugs.com |
| `condition` | string | consumer-facing condition label |
| `review` | string | patient review text (not used) |
| `rating` | int | 1–10 (not used) |
| `date` | string | review date (not used) |
| `usefulCount` | int | (not used) |

Condition labels are consumer-facing strings, not clinical terms. Strings like
"Birth Control", "Weight Loss", or "Anxiety" do not uniquely determine one
ICD-10-CM code. Mapping these to full ICD-10-CM codes via NLM text search
produces plausible but unreliable labels.

These rows must be treated as **weak supervision only** — suitable for
candidate generation or retrieval pre-training, not as direct classification
targets.

URL:
```
https://archive.ics.uci.edu/static/public/462/drug+review+dataset+drugs+com.zip
```

Quality: `weak` | Supervision: `weak` | Mapping method: `nlm_exact` or `nlm_fuzzy`
Confidence threshold: `>= 0.90` to be included in the dataset at all

---

### FDA FAERS — weak supervision only

Spontaneous adverse event reports. Indication field (`indi_pt`) contains the
reason the drug was prescribed, coded in MedDRA Preferred Terms.

**Vocabulary gap:** MedDRA and ICD-10-CM are not interchangeable. MedDRA is
organized around symptoms and adverse events for safety reporting; ICD-10-CM
is organized around diagnoses for clinical coding. A MedDRA Preferred Term
does not map 1:1 to one ICD-10-CM code, and NLM text search does not resolve
this ambiguity reliably. These rows are **weak supervision only**.

Scope: 2022–2024 quarterly files only (12 files). Older files use outdated
drug naming and indication terminology.

FAERS file naming inside each quarterly ZIP:
- `DRUG{YY}Q{N}.txt` — drug records (delimiter: `$`)
- `INDI{YY}Q{N}.txt` — indication records (delimiter: `$`)

Join condition to resolve polypharmacy correctly:
```python
DRUG.primaryid == INDI.primaryid AND DRUG.drug_seq == INDI.indi_drug_seq
```

This join is essential. A naive join on `primaryid` alone crosses unrelated
drugs with unrelated indications in multi-drug reports.

URL pattern:
```
https://ftp.fda.gov/MedWatch/Safety_Alerts/AdverseEvents/FAERS/ASCII/faers_ascii_{YEAR}Q{Q}.zip
```

Quality: `weak` | Supervision: `weak` | Mapping method: `nlm_exact` or `nlm_fuzzy`
Confidence threshold: `>= 0.90` to be included in the dataset at all

---

### ICD-10-CM Official File — Reference Only

Used for code validation and canonical descriptions. Not a training source.

URL:
```
https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Publications/ICD10CM/2025/icd10cm-codes-April-1-2025.txt
```

Format: each line is `CODE<whitespace>DESCRIPTION`

---

## Normalization Rules

### Medication normalization (`normalize_medication`)

1. Lowercase and strip whitespace on the raw string
2. Call RxNorm API: `GET /REST/rxcui.json?name={name}&search=2`
3. If rxcui found, fetch preferred name: `GET /REST/rxcui/{rxcui}/properties.json`
4. Use preferred name as `medication_text`
5. If no RxNorm match, use the lowercased raw string
6. Cache all API results in `data/interim/rxnorm_cache.db` (sqlite)

### Complaint normalization (`normalize_complaint`)

1. Lowercase
2. Trim whitespace
3. Collapse repeated spaces to single space
4. Preserve raw string separately

### ICD code normalization (`normalize_icd_code`)

1. Uppercase
2. Strip whitespace
3. Validate against official ICD-10-CM lookup (reject if not found)
4. Keep full precision code (do not collapse to 3-digit)
5. Fill `icd_10_description` from the official lookup table

---

## NLM Clinical Tables API

Used by both UCI and FAERS processors for condition/indication text → ICD-10-CM.

Endpoint:
```
GET https://clinicaltables.nlm.nih.gov/api/icd10cm/v3/search?sf=code,name&terms={text}&maxList=5
```

Response structure:
```json
[total_count, ["CODE1", "CODE2", ...], null, [["CODE1", "DESC1"], ["CODE2", "DESC2"], ...]]
```

Confidence scoring:
- `nlm_exact`: normalized query string matches normalized result description exactly → confidence `1.0`
- `nlm_fuzzy`: partial token overlap → confidence = `overlap_ratio` (only kept if >= 0.90)
- No match → row rejected, written to reject file

Cache: `data/interim/nlm_icd_cache.db` (sqlite, keyed on normalized query string)

**Label reliability caveat:** A high `mapping_confidence` score means the
query string was a good lexical match to an ICD-10-CM description. It does
not mean the mapping is clinically correct. MedDRA terms and consumer condition
strings are different vocabularies; token overlap is not clinical equivalence.
All rows mapped via this API carry `supervision_type = weak` regardless of
confidence score.

---

## Merge Logic

Order of operations in `merge.py`:

1. Load `data/interim/nhanes.parquet`, `data/interim/uci.parquet`,
   `data/interim/faers.parquet`
2. Standardize all columns to the canonical schema
3. Validate all ICD codes against the official lookup; drop invalid codes
4. Fill `icd_10_description` from the official lookup
5. Apply quality filter:
   - Keep all `high_trust`
   - Keep `weak` with `mapping_confidence >= 0.90`
   - Drop rows below confidence threshold (written to reject files)
6. Near-exact dedup: remove rows where `(medication_text, chief_complaint_text,
   icd_10_code)` are all identical after normalization. Rows that share the
   same drug and ICD code but differ in complaint text or duration both survive
   — they are distinct training examples, not duplicates.
7. Apply per-code cap: for each `icd_10_code`, if row count > `MAX_ROWS_PER_ICD_CODE`
   (500), retain `high_trust` rows first, then sample remaining `weak` rows
   with `random_state=42`
8. Save:
   - `data/processed/unified_icd_dataset.parquet` (all rows, all tiers — for audit/exploration)
   - `data/processed/unified_icd_dataset.csv`
   Note: `split.py` (next step) writes the final `strong_*` / `weak_*` artifact files.

---

## Train/Valid/Test Split

Split logic in `split.py`:

- Group rows by `(medication_text, icd_10_code)` pair
- Assign each group entirely to one split — the same drug-code pair never
  crosses train and test. Multiple rows in the same group (same drug+code,
  different complaints) are all assigned to the same split together.
- Target ratio: 70% train / 15% valid / 15% test
- Shuffle groups with `random_state=42` before assignment
- Add `split` column to the unified dataset

**Output contract — two separate artifact sets:**

`split.py` writes the split column into the unified dataset, then filters
into two named output sets that make the supervision boundary explicit:

```
data/processed/
    strong_train.parquet   ← supervision_type == strong, split == train
    strong_valid.parquet   ← supervision_type == strong, split == valid
    strong_test.parquet    ← supervision_type == strong, split == test

    weak_train.parquet     ← supervision_type == weak, split == train
    weak_valid.parquet     ← supervision_type == weak, split == valid
    weak_test.parquet      ← supervision_type == weak, split == test
```

The `strong_*` files are the contract for direct supervised training and
primary evaluation. The `weak_*` files are opt-in; a training script that
only loads `strong_train.parquet` will never accidentally train on unreliable
labels.

`unified_icd_dataset.parquet` (all tiers, all splits) is also kept for
exploration and auditing, but is not the artifact handed to model training.

---

## File Layout

```
ICD/
├── data/
│   ├── raw/
│   │   ├── nhanes/          # .XPT files, one per survey cycle
│   │   ├── uci/             # drugsComTrain.tsv, drugsComTest.tsv
│   │   ├── faers/           # quarterly ZIPs and extracted .txt files
│   │   └── icd10/           # icd10cm-codes-April-1-2025.txt
│   ├── interim/
│   │   ├── nhanes.parquet
│   │   ├── uci.parquet
│   │   ├── uci_rejects.parquet
│   │   ├── faers.parquet
│   │   ├── faers_rejects.parquet
│   │   ├── icd10_reference.parquet
│   │   ├── rxnorm_cache.db
│   │   └── nlm_icd_cache.db
│   └── processed/
│       ├── unified_icd_dataset.parquet  # all tiers + splits; for audit/exploration
│       ├── unified_icd_dataset.csv
│       ├── strong_train.parquet         # high_trust only — use for supervised training
│       ├── strong_valid.parquet
│       ├── strong_test.parquet
│       ├── weak_train.parquet           # weak only — opt-in for noise-robust methods
│       ├── weak_valid.parquet
│       └── weak_test.parquet
├── src/
│   ├── __init__.py
│   ├── config.py            # URLs, paths, constants
│   ├── download.py          # fetches all raw files
│   ├── icd_lookup.py        # loads and validates ICD-10-CM reference
│   ├── normalize.py         # medication, complaint, ICD normalization + caches
│   ├── process_nhanes.py    # NHANES extractor → high_trust / strong rows
│   ├── process_uci.py       # UCI extractor + NLM mapping → weak rows
│   ├── process_faers.py     # FAERS extractor + NLM mapping → weak rows
│   ├── merge.py             # merge, filter, cap, dedup
│   ├── split.py             # medication-aware train/valid/test split
│   └── quality_checks.py    # audit reports and validation
├── notebooks/
│   └── dataset_audit.ipynb  # row counts, top codes, top drugs, reject analysis
├── main.py                  # CLI entrypoints: download | build | audit
├── requirements.txt
└── IMPLEMENTATION.md
```

---

## Running the Pipeline

```bash
# Install dependencies
pip install -r requirements.txt

# Step 1: Download all raw files
python main.py download

# Step 2: Build the unified dataset
python main.py build

# Step 3: Run audit report
python main.py audit
```

`build` runs these steps in order:
1. Build ICD-10-CM reference
2. Extract NHANES → `data/interim/nhanes.parquet` (high_trust / strong)
3. Extract UCI → `data/interim/uci.parquet` (weak)
4. Extract FAERS → `data/interim/faers.parquet` (weak)
5. Merge, filter, per-code cap, near-exact dedup → `unified_icd_dataset.parquet`
6. Split → `strong_train/valid/test.parquet` + `weak_train/valid/test.parquet`

Row counts are printed after each step.

---

## Dependencies

```
pandas>=2.0.0
pyarrow>=14.0.0
requests>=2.31.0
tqdm>=4.66.0
pyreadstat>=1.2.0
```

No paid APIs. No institutional credentials. All caches are local sqlite files.

---

## Expected Output Size (v1)

| Source | Supervision | Output artifact | Raw rows | After mapping + filter | After near-exact dedup + cap |
|--------|-------------|-----------------|----------|----------------------|------------------------------|
| NHANES (4 cycles, unpivoted) | strong | `strong_*.parquet` | ~120,000 | ~100,000 | ~90,000 |
| UCI Drug Review | weak | `weak_*.parquet` | ~215,000 | ~60,000–80,000 | ~50,000–70,000 |
| FAERS (2022–2024) | weak | `weak_*.parquet` | ~2,000,000 | ~300,000–500,000 | ~150,000 |
| **Total** | | | | | **~290,000–310,000** |

Estimates. UCI/FAERS totals depend on NLM mapping hit rate. Near-exact dedup
(on full sample tuple) preserves more rows than the previous drug-code pair
dedup, so `weak_*` counts are higher than earlier estimates.

---

## Quality Tiers Summary

| Tier | Supervision | Source | How label was assigned | Training use | Included in v1 |
|------|-------------|--------|----------------------|--------------|----------------|
| `high_trust` | `strong` | NHANES | ICD-10-CM code directly in source record (NCHS-coded) | Direct classification target | Yes |
| `weak` | `weak` | UCI, FAERS | Condition/indication text → NLM text search, confidence >= 0.90 | Candidate generation, retrieval pre-training, noise-robust methods only | Yes |
| (rejected) | — | UCI, FAERS | Confidence < 0.90 or no NLM match | Not used | No |

**Training filter recommendation for v1:**
- Primary training: `supervision_type == strong` (NHANES only)
- Secondary / augmentation: `supervision_type == weak` with noise-aware loss
- Primary evaluation: `supervision_type == strong` test split only

---

## Modeling Notes

### What this dataset is

This is a **single-label-per-row** dataset. Each row maps one (medication,
complaint, duration) tuple to one ICD-10-CM code. NHANES is unpivoted into
one row per reason; no row has a set-valued target. This is a deliberate
design choice — not a limitation to hide.

This dataset is suitable for:
- Single-label ICD-10-CM classification (use `high_trust` rows as targets)
- Medication + complaint → ICD candidate generation / ranking (use all rows)
- Retrieval pre-training over the ICD-10-CM code space
- Weak supervision baselines and noise-robust training experiments

### What this dataset is not

- It is not a multi-label dataset. For true multi-label training you would
  need an encounter-level representation that groups all conditions for a
  patient visit into a set-valued target. That would require chart-coded
  clinical data (e.g. MIMIC via PhysioNet credentialing) and a different
  schema design.
- It is not a clinical ground-truth dataset. NHANES is the best available
  open source but is participant-reported, not clinician-coded at the point
  of care.

### Recommended training strategy

1. Train on `supervision_type == strong` (NHANES) rows as the primary
   supervised objective.
2. Optionally pre-train or fine-tune with `supervision_type == weak` rows
   using label smoothing or a noise-aware loss to exploit scale without
   propagating label noise.
3. Evaluate exclusively on the `supervision_type == strong` test split.

---

## Sources

- NHANES RXQ_RX documentation: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/RXQ_RX_J.htm
- ICD-10-CM FY2025 files: https://www.cdc.gov/nchs/icd/icd-10-cm/files.html
- NLM ICD-10-CM API docs: https://clinicaltables.nlm.nih.gov/apidoc/icd10cm/v3/doc.html
- NLM RxNorm API docs: https://lhncbc.nlm.nih.gov/RxNav/APIs/RxNormAPIs.html
- FDA FAERS quarterly data: https://www.fda.gov/drugs/fda-adverse-event-reporting-system-faers/fda-adverse-event-reporting-system-faers-latest-quarterly-data-files
- UCI Drug Review dataset: https://archive.uci.edu/dataset/462/drug+review+dataset+drugs+com
