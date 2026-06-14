"""
Test: extract obligations from a regulatory act folder in three steps.

Step 0 — Classify documents: identify base docs, amendments, third-party analyses.
          Saves _document_map.json. Skips docs that are not authoritative or
          that should be merged into their base document.
Step 1 — Extract per document in PARALLEL (up to CONCURRENCY docs at once).
          Loads document map from step0. Merges amendments into base docs.
          Saves one JSON per doc. Skips already-done docs on re-run (resume).
Step 2 — Consolidate all per-doc results into a single _FINAL_obligations.json.

Usage:
    cd /Users/amodjoshi/Nyai/compliance-mcp
    .venv/bin/python tests/test_obligation_tool.py              # step0 + step1 + step2
    .venv/bin/python tests/test_obligation_tool.py step0        # classify only
    .venv/bin/python tests/test_obligation_tool.py step1        # extract only (uses existing map)
    .venv/bin/python tests/test_obligation_tool.py step2        # consolidate only
    .venv/bin/python tests/test_obligation_tool.py <json_path>  # single file
"""
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from app.interfaces.mcp.dspy.config import ensure_dspy_configured
from app.interfaces.mcp.tools.document_classifier import DocumentClassifier, DocumentMap
from app.interfaces.mcp.tools.obligation_tools import CreateObligationsTool, ObligationItem

ACT_FOLDER    = Path("/Users/amodjoshi/Downloads/08_Consumer_Protection_Act_2019")
OUTPUT_DIR    = Path(__file__).parent / "output_consumer_protection"
EXCLUDE_TYPES = {"Orders"}
CONCURRENCY   = 8   # parallel document extractions
MAP_FILE      = OUTPUT_DIR / "_document_map.json"


# ── Step 0: document classification ───────────────────────────────────────────

async def step0_classify(files: list[tuple[str, Path]]) -> DocumentMap:
    OUTPUT_DIR.mkdir(exist_ok=True)

    if MAP_FILE.exists():
        print(f"\nLoading existing document map: {MAP_FILE}")
        return DocumentClassifier.load_map(MAP_FILE)

    print(f"\n{'='*70}")
    print(f"STEP 0 — Classify {len(files)} documents")
    print(f"{'='*70}\n")

    classifier = DocumentClassifier()
    t0 = time.time()

    doc_map = await asyncio.to_thread(classifier.classify_all, files)

    elapsed = time.time() - t0
    should_extract = sum(1 for i in doc_map.values() if i.should_extract)
    skipped        = len(doc_map) - should_extract
    print(f"\nClassification done in {elapsed:.1f}s")
    print(f"  Will extract : {should_extract} documents")
    print(f"  Will skip    : {skipped} documents (third-party analyses, gazette notifications, admin rules)")

    DocumentClassifier.save_map(doc_map, MAP_FILE)
    print(f"  Map saved    : {MAP_FILE}\n")
    return doc_map


# ── helpers ────────────────────────────────────────────────────────────────────

def collect_json_files(folder: Path) -> list[tuple[str, Path]]:
    files = []
    for json_dir in sorted(folder.glob("*/json")):
        doc_type = json_dir.parent.name
        if doc_type in EXCLUDE_TYPES:
            print(f"  [skip] {doc_type}/")
            continue
        for jf in sorted(json_dir.glob("*.json")):
            files.append((doc_type, jf))
    return files


def print_obligations(obligations: list[dict], limit: int = 0) -> None:
    show = obligations[:limit] if limit else obligations
    for obl in show:
        print(f"  [{obl['obligation_id']}] {obl['title']}")
        print(f"    Type: {obl['obligation_type']}  |  Frequency: {obl['frequency']}")
        print(f"    Citation: {obl['source_citation']}  |  Deadline: {obl['deadline']}")
        print(f"    Responsible: {obl['responsible_party']}")
        print(f"    Penalty: {obl['penalty']}")
        desc = obl["description"]
        print(f"    Desc: {desc[:200]}{'...' if len(desc) > 200 else ''}")
        print()
    if limit and len(obligations) > limit:
        print(f"  ... and {len(obligations) - limit} more\n")


# ── Step 1: parallel extraction ────────────────────────────────────────────────

def _extract_one_sync(
    tool: CreateObligationsTool,
    jf: Path,
    source_name: str,
    doc_type: str = "Other",
    amendment_files: list = None,
) -> dict:
    """Blocking extraction — runs in a thread so asyncio event loop stays free."""
    import json as _json

    data = _json.loads(jf.read_text(encoding="utf-8"))
    text = tool._extract_text_from_legal_json(data)

    # Merge amendment/corrigendum texts into the base document text
    if amendment_files:
        for _atype, amend_jf in amendment_files:
            try:
                amend_data = _json.loads(amend_jf.read_text(encoding="utf-8"))
                amend_text = tool._extract_text_from_legal_json(amend_data)
                if amend_text.strip():
                    text += (
                        f"\n\n{'='*60}\n"
                        f"AMENDMENT / CORRIGENDUM: {amend_jf.stem.replace('_', ' ')}\n"
                        f"{'='*60}\n"
                        + amend_text
                    )
            except Exception as exc:
                print(f"    [warn] Could not read amendment {amend_jf.name}: {exc}", flush=True)

    if not text.strip():
        return {"total_count": 0, "obligations": [], "source_name": source_name}

    tool._ensure_programs()
    raw = tool._extract_all(text, source_name, doc_type=doc_type)
    tool._assign_ids(raw)
    return {
        "source_name": source_name,
        "doc_type": doc_type,
        "amendment_count": len(amendment_files) if amendment_files else 0,
        "total_count": len(raw),
        "obligations": [o.model_dump() for o in raw],
    }


async def extract_one(
    semaphore: asyncio.Semaphore,
    tool: CreateObligationsTool,
    idx: int,
    total: int,
    group: dict,
) -> tuple[str, int]:
    doc_type, jf = group["primary"]
    amendment_files = group["amendments"]
    actual_doc_type = group["doc_type"]
    source_name = group["source_name"]
    out_file = OUTPUT_DIR / f"{jf.stem}.json"

    label = jf.name
    if amendment_files:
        label += f" (+{len(amendment_files)} amendment{'s' if len(amendment_files)>1 else ''})"

    if out_file.exists():
        existing = json.loads(out_file.read_text())
        count = existing.get("total_count", 0)
        print(f"  [{idx:02d}/{total}] {doc_type}/{label}  [SKIP — {count} obligations]")
        return jf.stem, count

    async with semaphore:
        print(f"  [{idx:02d}/{total}] {doc_type}/{label} ...", flush=True)
        t0 = time.time()
        try:
            result_data = await asyncio.to_thread(
                _extract_one_sync, tool, jf, source_name, actual_doc_type, amendment_files
            )
        except Exception as exc:
            elapsed = time.time() - t0
            print(f"    ERROR ({elapsed:.1f}s): {exc}")
            out_file.write_text(json.dumps({"error": str(exc), "total_count": 0, "obligations": []}, indent=2))
            return jf.stem, 0

        elapsed = time.time() - t0
        count = result_data.get("total_count", 0)
        amend_note = f" (merged {len(amendment_files)} amendment{'s' if len(amendment_files)>1 else ''})" if amendment_files else ""
        print(f"    → {count} obligations  ({elapsed:.1f}s){amend_note}")
        out_file.write_text(json.dumps(result_data, indent=2, ensure_ascii=False))
        return jf.stem, count


async def step1_extract(
    tool: CreateObligationsTool,
    files: list[tuple[str, Path]],
    doc_map: DocumentMap | None = None,
) -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Build extraction groups from document map (or fall back to all files)
    if doc_map:
        classifier = DocumentClassifier()
        groups = classifier.build_extraction_groups(doc_map, files)
        skipped = len(files) - len(groups)
        print(f"\n{'='*70}")
        print(f"STEP 1 — Extract obligations ({len(groups)} docs after classification, {skipped} skipped, {CONCURRENCY} parallel)")
        print(f"Output : {OUTPUT_DIR}")
        print(f"{'='*70}\n")
    else:
        # No map — extract all files with folder name as doc_type
        groups = [
            {"primary": (dt, jf), "amendments": [], "source_name": jf.stem.replace("_", " "), "doc_type": dt}
            for dt, jf in files
        ]
        print(f"\n{'='*70}")
        print(f"STEP 1 — Extract obligations ({len(groups)} docs, {CONCURRENCY} parallel) [no document map]")
        print(f"Output : {OUTPUT_DIR}")
        print(f"{'='*70}\n")

    semaphore = asyncio.Semaphore(CONCURRENCY)
    tasks = [
        extract_one(semaphore, tool, idx, len(groups), group)
        for idx, group in enumerate(groups, 1)
    ]

    t0 = time.time()
    results = await asyncio.gather(*tasks)
    elapsed = time.time() - t0

    total_obligations = sum(c for _, c in results)
    print(f"\nStep 1 done in {elapsed:.1f}s — {total_obligations} raw obligations across {len(groups)} docs")


# ── Step 2: consolidate ────────────────────────────────────────────────────────

async def step2_consolidate(tool: CreateObligationsTool) -> None:
    out_files = sorted(f for f in OUTPUT_DIR.glob("*.json") if not f.name.startswith("_"))
    if not out_files:
        print("No per-doc output found. Run step1 first.")
        return

    print(f"\n{'='*70}")
    print(f"STEP 2 — Consolidate {len(out_files)} documents")
    print(f"{'='*70}\n")

    all_raw: list[ObligationItem] = []
    doc_sources: list[str] = []

    for f in out_files:
        data = json.loads(f.read_text())
        obligations = data.get("obligations", [])
        if not obligations:
            continue
        source = data.get("source_name", f.stem)
        print(f"  {f.name}: {len(obligations)} obligations")
        for o in obligations:
            all_raw.append(ObligationItem(**o))
        doc_sources.append(source)

    print(f"\nTotal raw obligations: {len(all_raw)}")

    if not all_raw:
        print("Nothing to consolidate.")
        return

    tool._ensure_programs()
    print("Running batched consolidation...\n")
    t0 = time.time()

    try:
        final = tool._consolidate_large(all_raw)
    except Exception as exc:
        print(f"Consolidation failed ({exc}) — saving deduplicated raw obligations")
        final = tool._assign_ids(all_raw)

    elapsed = time.time() - t0
    obligation_dicts = [o.model_dump() for o in final]

    print(f"\n{'='*70}")
    print(f"FINAL: {len(obligation_dicts)} consolidated obligations  ({elapsed:.1f}s)")
    print(f"{'='*70}\n")
    print_obligations(obligation_dicts, limit=10)

    final_out = OUTPUT_DIR / "_FINAL_obligations.json"
    final_out.write_text(json.dumps({
        "source_name": "Consumer Protection Act 2019 — Complete",
        "total_count": len(obligation_dicts),
        "documents": doc_sources,
        "obligations": obligation_dicts,
    }, indent=2, ensure_ascii=False))
    print(f"Full output → {final_out}")


# ── single file mode ───────────────────────────────────────────────────────────

async def run_single_file(tool: CreateObligationsTool, path: Path) -> None:
    print(f"\nMode  : SINGLE FILE — {path.name}")
    t0 = time.time()
    result = await tool.execute(
        {"file_path": str(path), "source_name": path.stem.replace("_", " ")},
        mode="with_llm",
    )
    elapsed = time.time() - t0
    if not result.success:
        print(f"ERROR: {result.error}")
        return
    print(f"\n{result.summary}  ({elapsed:.1f}s)")
    print_obligations(result.data.get("obligations", []))
    out = OUTPUT_DIR / f"{path.stem}.json"
    OUTPUT_DIR.mkdir(exist_ok=True)
    out.write_text(json.dumps(result.data, indent=2, ensure_ascii=False))
    print(f"Output → {out}")


# ── main ───────────────────────────────────────────────────────────────────────

async def main():
    ensure_dspy_configured()
    tool = CreateObligationsTool()
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"

    if arg == "step0":
        files = collect_json_files(ACT_FOLDER)
        await step0_classify(files)

    elif arg == "step1":
        files = collect_json_files(ACT_FOLDER)
        doc_map = DocumentClassifier.load_map(MAP_FILE) if MAP_FILE.exists() else None
        if not doc_map:
            print("No document map found — run step0 first for best results. Extracting all docs.")
        await step1_extract(tool, files, doc_map)

    elif arg == "step2":
        await step2_consolidate(tool)

    elif Path(arg).exists() and Path(arg).is_file():
        await run_single_file(tool, Path(arg))

    else:
        # Full pipeline: step0 → step1 → step2
        files = collect_json_files(ACT_FOLDER)
        doc_map = await step0_classify(files)
        await step1_extract(tool, files, doc_map)
        await step2_consolidate(tool)


if __name__ == "__main__":
    asyncio.run(main())
