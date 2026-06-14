# Obligation Extraction — Flow & Thought Process

## Overview

The obligation extraction pipeline converts a folder of raw legal documents (Acts, Rules, Guidelines, Advisories, Amendments, and miscellaneous files) into a structured, deduplicated list of compliance obligations. It is designed to be **generic** — it works for any Indian regulatory act ecosystem, not just Consumer Protection.

The pipeline runs in three sequential steps:

```
Step 0: Classify        →   Step 1: Extract        →   Step 2: Consolidate
(What should we read?)      (What does each say?)       (Remove duplicates)
```

---

## The Core Problem

A regulatory act folder is not a clean set of authoritative sources. It contains:

- **Base legislation** — the Act, Rules, Guidelines that actually create obligations
- **Amendments and Corrigendums** — official modifications to base documents
- **Gazette notifications** — activate existing provisions; create no new obligations
- **Third-party analyses** — law firm commentaries (Trilegal, PrimusPartners, Cyril Shroff, NLS) that summarise the official docs but are not authoritative sources
- **Administrative rules** — staff recruitment, salaries, internal procedures with no private-party obligations
- **Misplaced content** — documents stored in the wrong folder (e.g., E-Commerce Rules stored under `Notifications/`), or JSON files containing completely wrong content (government securities data in a Legal Metrology file)

If you extract obligations naively from all 49 documents, you get:
- Duplicate obligations from the official guideline AND three law firm analyses of the same guideline
- Iron ore mining labour obligations in a Consumer Protection output (wrong-content JSON)
- Both the old version and the amended version of the same obligation
- 1,207 raw obligations that consolidate to 881 — with significant noise

---

## Step 0: Document Classification

### What it does
Runs one LLM call per document to classify it and map relationships.

### Why LLM and not rules
Naming conventions are inconsistent across act folders:
- `Consumer_Protection_ECommerce_Rules_2020` is stored in the `Notifications/` subfolder
- `Consumer_Protection_ECommerce_Amendment_Rules_2021_Analysis` is named like an amendment but is actually a Trilegal law firm analysis
- `CCPA_Greenwashing_Guidelines_2024_CyrilShroff` looks like official CCPA guidelines but is a Cyril Shroff commentary
- Three files contain completely wrong content (iron ore, highway acquisition, government securities) despite their filenames suggesting CPA-related content

Pure filename/folder matching cannot reliably distinguish these cases. The JSON files contain a `type_specific_metadata` field that explicitly describes the document origin — "This document is a legal analysis prepared by Trilegal law firm" — which makes LLM classification highly accurate with a short, cheap prompt.

### What the classifier outputs per document
```
doc_class:       base | amendment | corrigendum | gazette_notification | 
                 third_party_analysis | other
actual_doc_type: Act | Rules | Guidelines | Advisory | Notification | 
                 Amendment | Corrigendum | Annual Report | Other
amends:          stem of the base document this modifies (if applicable)
should_extract:  true/false
reasoning:       one-sentence explanation
```

### Decision rules
| Class | should_extract | Reason |
|---|---|---|
| base | true | Primary authoritative source |
| amendment | false | Merged into base before extraction |
| corrigendum | false | Merged into base before extraction |
| gazette_notification | false | Activates existing provisions; creates no new ones |
| third_party_analysis | false | Not an authoritative source |
| other | false | Administrative/internal rules, no private-party obligations |

### Result for Consumer Protection Act 2019
- 49 documents → 23 to extract, 26 skipped
- Correctly skipped: Trilegal ×2, PrimusPartners, NLS commentary, Annual Report, 5 gazette notifications, 7 NCDRC recruitment/salary rules, 3 wrong-content files
- Correctly identified amendments: Mediation Act 2023 → merges into CPA base; E-Commerce Amendment 2021 → merges into E-Commerce Rules; CDRC Amendment Rules ×2; Qualification Amendment ×2; Salary Amendment

---

## Step 1: Extraction

### What it does
For each document group (base + its amendments), extracts structured obligations using DSPy ChainOfThought.

### Amendment merging
When a base document has amendments, their text is appended to the base text before extraction:
```
[Base text: Consumer Protection E-Commerce Rules 2020]
============================================================
AMENDMENT / CORRIGENDUM: Consumer Protection ECommerce Amendment Rules 2021
============================================================
[Amendment text]
```

The extractor sees one unified text and produces one set of obligations — there is no possibility of extracting both the old and the new version of the same obligation as separate items.

### What the extractor receives per chunk
- `regulation_text`: the text chunk
- `source_name`: document name for source citations
- `doc_type`: actual document type (Act/Rules/Guidelines/Advisory/etc.)

### Why doc_type matters for extraction
Different document types require different extraction postures:
- **Act**: dense — every sub-section with "shall" is a candidate
- **Rules**: high yield — specific duties on private parties
- **Guidelines**: medium — treat "should" as mandatory when issued under Section 18 CCPA powers
- **Advisory**: low — 2-5 obligations max; don't extract narrative
- **Annual Report**: near-zero — only if a new obligation is explicitly announced

### Extraction filters in the prompt
1. **Normative signal filter**: only extract SHALL/MUST/SHALL NOT/IS REQUIRED TO — skip MAY/SHOULD/IS ENTITLED TO
2. **Scope filter**: in-scope instruments listed explicitly; Industrial Disputes Act, Essential Commodities Act, BIS Act etc. are out of scope
3. **Government obligation filter**: extract duties on government bodies only if they directly affect a private party's right (e.g. "Commission shall decide within 21 days"), skip pure admin duties
4. **Granularity rule**: extract at sub-section level — one sub-section with five duties produces five obligations

### Obligation schema
Each obligation has:
- `title` — 5-12 words, imperative verb
- `description` — 1-4 sentences, WHO/WHAT/WHEN/HOW
- `source_citation` — "Section X / Rule Y, [Instrument Name]"
- `obligation_type` — disclosure | reporting | record-keeping | approval | payment | **prohibition** | **procedural** | other
- `frequency` — event-triggered | one-time | **continuous** | annual | quarterly | monthly | daily | periodic | **as-required** | N/A
- `deadline` — specific date/period, or "Not specified"
- `responsible_party` — specific entity class
- `penalty` — specific figures, cross-reference, or "Not specified in this instrument" (never bare "N/A")

### Parallelism
Up to 8 documents processed concurrently using `asyncio.to_thread` per document. Each document's extraction is fully synchronous internally (sequential chunk processing) — the parallelism is at the document level.

### Resume support
Per-document output JSON files are saved as each doc completes. Re-running step1 skips already-completed documents, enabling resume after interruption.

---

## Step 2: Consolidation

### Why consolidation is needed
Even with amendment merging in step1, the same obligation concept can appear multiple times:
- The same duty stated in the Act AND reiterated verbatim in the Rules
- Minor wording variation across chunks of a long document (chunk overlap)
- The same prohibition appearing in both the base Guidelines and a more specific Advisory

### How it works
Batched consolidation using DSPy ChainOfThought (`ConsolidateObligations`):
1. Group obligations in batches of 40
2. LLM deduplicates and merges near-duplicates within each batch
3. After all batches: check if total reduction < 2% → stop (converged)
4. If not converged and passes < 3: run another pass
5. Maximum 3 passes

### Convergence logic
```
reduction = (input_count - output_count) / input_count
if pass >= MAX_PASSES or reduction < 0.02: stop
```

This prevents infinite passes on a dataset that has already converged. In practice, most of the deduplication happens in Pass 1 (the greatest reduction), with subsequent passes finding only marginal overlaps.

### Result for Consumer Protection Act 2019
```
480 raw → Pass 1: 375 → Pass 2: 323 → Pass 3: 288 (converged at 10.8% reduction)
```

---

## Before vs. After

| Metric | Original approach | With classification pre-pass |
|---|---|---|
| Documents processed | 49 | 23 |
| Includes third-party analyses | Yes (Trilegal ×2, PrimusPartners, NLS) | No |
| Includes wrong-content files | Yes (iron ore, highway, securities) | No |
| Amendment handling | Separate extraction → noisy consolidation | Merged before extraction |
| Raw obligations | 1,207 | 480 |
| Final obligations | 881 | 288 |
| Out-of-scope obligations (iron ore, industrial disputes) | Present | Absent |
| Source citations | Mixed (some citing law firm analyses) | Authoritative only |

---

## Key Design Decisions

**1. Classification before extraction, not during**
Trying to scope-filter inside the extractor prompt is fragile — the LLM is reading dense legal text and may miss signals about document origin. A dedicated classification step reads lightweight metadata (`type_specific_metadata`, `summary`, `issuing_authority`) and makes a single focused decision before any heavy extraction work starts.

**2. Merge amendments at text level, not at obligation level**
Attempting to reconcile "obligation A was amended to say X instead of Y" in the consolidation pass is unreliable — the LLM doesn't know which version supersedes. Merging the amendment text into the base document before extraction means the extractor sees the full picture and produces the current-state obligation directly.

**3. Document map is saved and reusable**
Classification costs ~100s and ~49 LLM calls. The result is saved as `_document_map.json` and loaded on subsequent runs. Re-run step1 or step2 without re-paying for step0.

**4. Fallback classification never blocks extraction**
If the LLM classification call fails for a document, the system falls back to a deterministic rule based on subfolder name and filename patterns (e.g., anything in `Amendments/` folder → `amendment`). This ensures the pipeline never silently drops a document due to a transient API error.

**5. No LLM in the extraction path for documents with empty content**
Many JSON files (Regulations, procedural Rules) have no substantive text content — their `_extract_text_from_legal_json` returns an empty or near-empty string. These are detected before any LLM call and return 0 obligations immediately (0.0s). The government obligation filter in the prompt catches the rest.

---

## File Structure

```
app/interfaces/mcp/tools/
  document_classifier.py     # Step 0 — classification and amendment mapping
  obligation_tools.py        # Step 1 — DSPy extraction, Step 2 — consolidation

tests/
  test_obligation_tool.py    # CLI runner: step0 / step1 / step2 / all
  output_<act_name>/
    _document_map.json       # Step 0 output — classification results
    <doc_stem>.json          # Step 1 output — per-document obligations
    _FINAL_obligations.json  # Step 2 output — consolidated final list
```

---

## Running the Pipeline

```bash
cd /Users/amodjoshi/Nyai/compliance-mcp

# Full pipeline (all three steps)
.venv/bin/python -u tests/test_obligation_tool.py

# Individual steps
.venv/bin/python -u tests/test_obligation_tool.py step0   # classify
.venv/bin/python -u tests/test_obligation_tool.py step1   # extract (loads map if exists)
.venv/bin/python -u tests/test_obligation_tool.py step2   # consolidate

# Single file
.venv/bin/python -u tests/test_obligation_tool.py /path/to/file.json
```

---

*Version 1.0 — June 2026 | NYAI Compliance MCP*
