import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from pydantic import BaseModel

from .base_tool import BaseTool, ToolResult

if TYPE_CHECKING:
    from app.interfaces.mcp.progress import ProgressReporter

logger = logging.getLogger(__name__)

CHUNK_SIZE = 6000   # chars per extraction chunk — larger = fewer LLM calls
CHUNK_OVERLAP = 1   # trailing paragraphs to keep for context between chunks


# ── Obligation schema ──────────────────────────────────────────────────────────

class ObligationItem(BaseModel):
    obligation_id: str = ""
    title: str
    description: str
    source_citation: str        # "Section X / Rule Y, [Instrument Name]"
    obligation_type: str        # disclosure | reporting | record-keeping | approval | payment | prohibition | procedural | other
    frequency: str              # event-triggered | one-time | continuous | annual | quarterly | monthly | daily | periodic | as-required | N/A
    deadline: str               # specific date/period, or "Not specified"
    responsible_party: str      # specific entity class (not "All persons" unless genuinely universal)
    penalty: str                # penalty text, or "Not specified in this instrument" — never bare "N/A"


# ── DSPy signatures (lazy import so missing dspy doesn't break the module) ────

def _build_dspy_programs():
    import dspy

    class ExtractObligations(dspy.Signature):
        """
        You are a legal obligation extraction engine for NYAI, India's legal compliance AI platform.
        Extract compliance obligations from Indian legal texts scoped to the Consumer Protection Act 2019 ecosystem.

        ── WHAT COUNTS AS AN OBLIGATION ────────────────────────────────────────────────
        Extract ONLY when the text contains: SHALL / MUST / SHALL NOT / MUST NOT /
        IS REQUIRED TO / IS PROHIBITED FROM / IS LIABLE TO.
        DO NOT extract: MAY / CAN / SHOULD (unless in a statutory instrument) / IS ENTITLED TO /
        government program narratives / statistics / budget figures / aspirational policy statements.

        ── SCOPE FILTER ────────────────────────────────────────────────────────────────
        IN SCOPE: Consumer Protection Act 2019, E-Commerce Rules 2020, Direct Selling Rules 2021,
        Consumer Protection (Mediation) Rules, CCPA Guidelines (Misleading Ads, Greenwashing,
        Dark Patterns), CCPA Advisories, Mediation Act 2023 (only provisions amending CPA),
        Legal Metrology / Packaged Commodities Rules when cited by CCPA.
        OUT OF SCOPE (skip entirely): Industrial Disputes Act, Essential Commodities Act,
        Official Languages Act, RTI Act, Prevention of Black-marketing Act,
        BIS Act (unless referenced by a CCPA instrument), POSH Act, pay commission rules.
        If a passage cites an out-of-scope Act as the source of an obligation, skip it.

        ── GOVERNMENT OBLIGATION FILTER ────────────────────────────────────────────────
        Extract obligations on government / regulatory bodies (CCPA, National Commission,
        Central Government) ONLY if they: (a) directly create or limit a private party right/duty,
        OR (b) are procedural deadlines affecting a private party (e.g. "Commission shall decide
        within 21 days"). Skip pure administrative duties (appointing staff, salaries, committees).

        ── DOCUMENT TYPE POSTURE ────────────────────────────────────────────────────────
        Act: dense — every sub-section with "shall" is a candidate; watch for definitional sections.
        Rules: high yield — specific duties on private parties.
        Guidelines: medium — treat "should" as mandatory when issued under Section 18 CCPA powers.
        Advisory: low — 2-5 obligations max; do not extract narrative.
        Annual Report: near-zero — only extract if a new obligation/direction is explicitly announced.
        Notification/Gazette: low-medium — extract effective-date obligations; scope-filter aggressively.
        Amendment: extract only amended obligations; note the baseline being modified.

        ── FIELD RULES ─────────────────────────────────────────────────────────────────
        title: 5-12 words, imperative verb or duty noun. Good: "Display Unit Price on Package Labels".
               Bad: "Unit Price", "Section 18 obligations", "Packaging requirements".
        source_citation: "Section X / Rule Y / Clause Z, [Instrument Name]". Always include section number.
               If none available (advisory), cite document name + heading.
        obligation_type: disclosure | reporting | record-keeping | approval | payment | prohibition | procedural | other.
               Do NOT default to "other" — prohibition and procedural are the most under-used types.
        frequency: event-triggered | one-time | continuous | annual | quarterly | monthly | daily | periodic | as-required | N/A.
               Use "continuous" for "must maintain at all times". Pick the dominant recurrence pattern only.
        deadline: specific date or period (e.g. "Within 30 days of complaint receipt"). Write "Not specified" if absent.
        responsible_party: specific entity class. Not "All persons" unless text is genuinely universal.
        penalty: quote specific figures where given. If cross-referenced: cite the cross-reference.
                 If absent anywhere in document: "Not specified in this instrument". NEVER write bare "N/A".

        ── GRANULARITY ─────────────────────────────────────────────────────────────────
        Extract at sub-section level. If one section has five distinct duties, extract five obligations.
        Do not merge distinct duties. Do not split inseparable compound duties.
        """
        regulation_text: str = dspy.InputField(
            desc="Regulatory / policy text chunk to analyze"
        )
        source_name: str = dspy.InputField(
            desc="Document name — use to construct source_citation values"
        )
        doc_type: str = dspy.InputField(
            desc=(
                "Document type — one of: Act | Rules | Guidelines | Advisory | "
                "Notification | Amendment | Corrigendum | Annual Report | Other. "
                "Determines extraction posture (see prompt rules above)."
            )
        )
        obligations: List[ObligationItem] = dspy.OutputField(
            desc=(
                "Every compliance obligation found in this chunk. "
                "Empty list if no normative obligations exist. "
                "Do NOT include out-of-scope obligations."
            )
        )

    class ConsolidateObligations(dspy.Signature):
        """
        You are a senior compliance lawyer reviewing a list of obligations extracted from
        multiple sections of a document. Some may be duplicates or near-duplicates extracted
        twice due to chunking overlaps.

        Your task:
        1. Remove exact duplicates (same obligation, same section).
        2. Merge near-duplicates (same duty stated slightly differently) into one entry —
           prefer the more complete / specific version and combine source citations.
        3. Preserve every distinct obligation — do NOT drop obligations to simplify.
        4. Set obligation_id to 'OBL-001', 'OBL-002', … in the output.
        """
        obligations_json: str = dspy.InputField(
            desc="JSON array of all extracted obligations — may contain duplicates"
        )
        consolidated: List[ObligationItem] = dspy.OutputField(
            desc="Final deduplicated, consolidated list of obligations with IDs assigned"
        )

    extractor = dspy.ChainOfThought(ExtractObligations)
    consolidator = dspy.ChainOfThought(ConsolidateObligations)
    return extractor, consolidator


# ── Tool ───────────────────────────────────────────────────────────────────────

class CreateObligationsTool(BaseTool):
    def __init__(self):
        super().__init__(
            name="create_obligations",
            description=(
                "Extract and structure compliance obligations from a regulatory document. "
                "Accepts a PDF file path, DOCX file path, raw text, or pre-structured JSON. "
                "Returns a structured list of obligations — each with title, description, "
                "source citation, obligation type, frequency, deadline, responsible party, "
                "and penalty information."
            ),
            category="compliance",
            supports_llm=True,
        )
        self._extractor = None
        self._consolidator = None

    def _ensure_programs(self):
        if self._extractor is None:
            self._extractor, self._consolidator = _build_dspy_programs()

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "folder_path": {
                    "type": "string",
                    "description": (
                        "Absolute path to an act folder. All JSON files under "
                        "*/json/ subfolders are processed together as one act's "
                        "compliance universe."
                    ),
                },
                "exclude_doc_types": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Subfolder names to skip (e.g. ['Orders']). "
                        "Default: ['Orders'] since enforcement orders are case-specific."
                    ),
                },
                "file_path": {
                    "type": "string",
                    "description": "Absolute path to a single PDF, DOCX, TXT, or JSON file",
                },
                "text": {
                    "type": "string",
                    "description": "Raw regulation / policy text",
                },
                "json_data": {
                    "type": "object",
                    "description": "Pre-structured JSON containing regulation content",
                },
                "source_name": {
                    "type": "string",
                    "description": "Human-readable name of the document (used in source citations)",
                },
                "doc_type": {
                    "type": "string",
                    "enum": ["Act", "Rules", "Guidelines", "Advisory", "Notification",
                             "Amendment", "Corrigendum", "Annual Report", "Other"],
                    "description": (
                        "Document type — controls extraction posture. "
                        "In folder mode this is inferred from the subfolder name. "
                        "Required for single-file mode to get accurate results."
                    ),
                    "default": "Other",
                },
                "mode": {
                    "type": "string",
                    "enum": ["with_llm", "no_llm"],
                    "default": "with_llm",
                },
            },
            "anyOf": [
                {"required": ["folder_path"]},
                {"required": ["text"]},
                {"required": ["file_path"]},
                {"required": ["json_data"]},
            ],
        }

    # ── no_llm: not supported ──────────────────────────────────────────────────

    async def execute_no_llm(self, arguments: Dict[str, Any]) -> ToolResult:
        return ToolResult(
            success=False,
            error=(
                "create_obligations requires mode='with_llm'. "
                "Obligation extraction needs an LLM — no deterministic fallback exists."
            ),
            mode_used="no_llm",
        )

    # ── with_llm: chunk → extract → consolidate ────────────────────────────────

    async def execute_with_llm(
        self,
        arguments: Dict[str, Any],
        reporter: Optional["ProgressReporter"] = None,
    ) -> ToolResult:
        self._ensure_programs()

        if arguments.get("folder_path"):
            return await self._run_folder_mode(arguments, reporter=reporter)
        return await self._run_single_mode(arguments)

    async def _run_single_mode(self, arguments: Dict[str, Any]) -> ToolResult:
        source_name = arguments.get("source_name") or "Unknown Document"
        doc_type = arguments.get("doc_type") or "Other"

        try:
            text = self._resolve_input(arguments)
        except Exception as exc:
            return ToolResult(success=False, error=f"Failed to read input: {exc}", mode_used="with_llm")

        if not text or not text.strip():
            return ToolResult(success=False, error="No text content found in input.", mode_used="with_llm")

        try:
            raw_obligations = self._extract_all(text, source_name, doc_type=doc_type)
        except Exception as exc:
            logger.exception("Extraction failed")
            return ToolResult(success=False, error=f"Extraction failed: {exc}", mode_used="with_llm")

        if not raw_obligations:
            return ToolResult(
                success=True,
                data={"obligations": [], "total_count": 0, "source_name": source_name},
                summary=f"No obligations found in '{source_name}'.",
                mode_used="with_llm",
            )

        try:
            final = self._consolidate(raw_obligations)
        except Exception as exc:
            logger.warning("Consolidation failed, using raw results: %s", exc)
            final = self._assign_ids(raw_obligations)

        obligation_dicts = [o.model_dump() for o in final]
        return ToolResult(
            success=True,
            data={"obligations": obligation_dicts, "total_count": len(obligation_dicts), "source_name": source_name},
            summary=f"Extracted {len(obligation_dicts)} obligations from '{source_name}'.",
            sources=[source_name],
            mode_used="with_llm",
        )

    async def _run_folder_mode(
        self,
        arguments: Dict[str, Any],
        reporter: Optional["ProgressReporter"] = None,
    ) -> ToolResult:
        def emit(msg: str, **kw):
            print(msg, flush=True)
            if reporter:
                reporter.update(msg, **kw)

        folder = Path(arguments["folder_path"])
        if not folder.exists() or not folder.is_dir():
            return ToolResult(success=False, error=f"Folder not found: {folder}", mode_used="with_llm")

        exclude = set(arguments.get("exclude_doc_types") or ["Orders"])
        act_name = arguments.get("source_name") or folder.name.replace("_", " ")

        json_files: List[tuple[str, Path]] = []
        for json_dir in sorted(folder.glob("*/json")):
            doc_type = json_dir.parent.name
            if doc_type in exclude:
                continue
            for jf in sorted(json_dir.glob("*.json")):
                json_files.append((doc_type, jf))

        if not json_files:
            return ToolResult(success=False, error=f"No JSON files found under {folder}/*/json/", mode_used="with_llm")

        total_docs = len(json_files)
        emit(f"Starting extraction: {total_docs} documents for '{act_name}'",
             stage="extract", total_docs=total_docs)

        all_raw: List[ObligationItem] = []
        doc_sources: List[str] = []

        for idx, (doc_type, jf) in enumerate(json_files, 1):
            source_name = f"{doc_type} — {jf.stem.replace('_', ' ')}"
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
                text = self._extract_text_from_legal_json(data)
                if not text.strip():
                    continue
                obligations = self._extract_all(text, source_name, doc_type=doc_type)
                all_raw.extend(obligations)
                doc_sources.append(source_name)
                emit(
                    f"[{idx}/{total_docs}] {jf.name} → {len(obligations)} obligations",
                    stage="extract", doc=jf.name, doc_index=idx,
                    total_docs=total_docs, obligations_found=len(obligations),
                )
            except Exception as exc:
                emit(f"[{idx}/{total_docs}] {jf.name} → ERROR: {exc}",
                     stage="extract", doc=jf.name, error=str(exc))

        if not all_raw:
            return ToolResult(
                success=True,
                data={"obligations": [], "total_count": 0, "source_name": act_name,
                      "documents_processed": len(doc_sources)},
                summary=f"No obligations found in '{act_name}'.",
                mode_used="with_llm",
            )

        emit(f"Extraction complete: {len(all_raw)} raw obligations from {len(doc_sources)} docs",
             stage="consolidate_start", raw_count=len(all_raw))

        try:
            final = self._consolidate_large(all_raw, reporter=reporter)
        except Exception as exc:
            logger.warning("Consolidation failed: %s", exc)
            final = self._assign_ids(all_raw)

        obligation_dicts = [o.model_dump() for o in final]
        emit(f"Done: {len(obligation_dicts)} final obligations",
             stage="done", total_count=len(obligation_dicts))

        return ToolResult(
            success=True,
            data={
                "obligations": obligation_dicts,
                "total_count": len(obligation_dicts),
                "source_name": act_name,
                "documents_processed": len(doc_sources),
                "documents": doc_sources,
            },
            summary=(
                f"Extracted {len(obligation_dicts)} consolidated obligations from "
                f"'{act_name}' ({len(doc_sources)} documents processed)."
            ),
            sources=doc_sources,
            mode_used="with_llm",
        )

    # ── input resolution ───────────────────────────────────────────────────────

    def _resolve_input(self, arguments: Dict[str, Any]) -> str:
        if arguments.get("file_path"):
            return self._read_file(arguments["file_path"])
        if arguments.get("text"):
            return arguments["text"]
        if arguments.get("json_data"):
            return self._extract_text_from_legal_json(arguments["json_data"])
        raise ValueError("One of 'text', 'file_path', or 'json_data' must be provided.")

    def _read_file(self, path: str) -> str:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"File not found: {path}")
        suffix = p.suffix.lower()
        if suffix == ".pdf":
            return self._read_pdf(p)
        if suffix in (".docx", ".doc"):
            return self._read_docx(p)
        if suffix == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            return self._extract_text_from_legal_json(data)
        if suffix in (".txt", ".md"):
            return p.read_text(encoding="utf-8")
        raise ValueError(f"Unsupported file type: {suffix}. Supported: pdf, docx, json, txt")

    def _extract_text_from_legal_json(self, data: Any) -> str:
        """
        Extract compact regulatory text from the Nyai legal JSON schema.

        Two document types:
        - Notification/Rule/Regulation/Guideline: has summary + key_provisions → single LLM call
        - Main statute (Act): has act_sections → compact section text, chunked in parallel
        """
        if not isinstance(data, dict):
            return json.dumps(data, indent=2, ensure_ascii=False)

        parts: List[str] = []

        # Document header
        for field in ("act_title", "subject_domain", "doc_type", "issuing_authority"):
            if data.get(field):
                parts.append(str(data[field]))

        # ── Path A: pre-processed docs (Notifications, Rules, etc.) ───────────
        if data.get("summary") or data.get("key_provisions"):
            if data.get("summary"):
                parts.append("\n--- Summary ---\n" + str(data["summary"]))

            provisions = data.get("key_provisions") or []
            if provisions:
                parts.append("\n--- Key Provisions ---")
                parts.extend(f"- {p}" for p in provisions if p)

            applicability = data.get("applicability") or {}
            if isinstance(applicability, dict) and applicability.get("description"):
                parts.append("\n--- Applicability ---\n" + applicability["description"])

            return "\n".join(parts)

        # ── Path B: main statute (act_sections) ────────────────────────────────
        sections = data.get("act_sections") or []
        if sections:
            parts.append("\n--- Sections ---")
            for sec in sections:
                sec_num = sec.get("section_number", "")
                heading = sec.get("section_heading", "")
                label = f"\nSection {sec_num}: {heading}"
                lines = [label]
                if sec.get("section_text"):
                    lines.append(sec["section_text"])
                for sub in sec.get("subsections") or []:
                    st = sub.get("subsection_text", "").strip()
                    if st:
                        lines.append(f"  ({sub.get('subsection_number','')}) {st}")
                    for cl in sub.get("clauses") or []:
                        ct = cl.get("clause_text", "").strip()
                        if ct:
                            lines.append(f"    ({cl.get('clause_number','')}) {ct}")
                parts.append("\n".join(lines))
            return "\n".join(parts)

        # ── Fallback: raw_text ─────────────────────────────────────────────────
        if data.get("raw_text"):
            parts.append("\n--- Raw Text ---\n" + str(data["raw_text"])[:12000])

        return "\n".join(parts)

    def _read_pdf(self, path: Path) -> str:
        try:
            import pdfplumber
        except ImportError:
            raise ImportError("pip install pdfplumber")
        with pdfplumber.open(path) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
        return "\n\n".join(pages)

    def _read_docx(self, path: Path) -> str:
        try:
            from docx import Document
        except ImportError:
            raise ImportError("pip install python-docx")
        doc = Document(str(path))
        return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())

    # ── chunking ───────────────────────────────────────────────────────────────

    def _chunk_text(self, text: str) -> List[str]:
        if len(text) <= CHUNK_SIZE:
            return [text]

        paragraphs = re.split(r"\n{2,}", text.strip())
        chunks: List[str] = []
        current: List[str] = []
        current_len = 0

        for para in paragraphs:
            para_len = len(para)
            if current_len + para_len > CHUNK_SIZE and current:
                chunks.append("\n\n".join(current))
                # Keep trailing paragraph(s) for overlap context
                current = current[-CHUNK_OVERLAP:] if CHUNK_OVERLAP else []
                current_len = sum(len(p) for p in current)
            current.append(para)
            current_len += para_len

        if current:
            chunks.append("\n\n".join(current))

        return chunks

    # ── extraction ─────────────────────────────────────────────────────────────

    def _extract_chunk(self, chunk: str, source_name: str, idx: int, doc_type: str = "Other") -> List[ObligationItem]:
        try:
            result = self._extractor(regulation_text=chunk, source_name=source_name, doc_type=doc_type)
            found = result.obligations or []
            logger.info("  Chunk %d → %d obligations", idx, len(found))
            return found
        except Exception as exc:
            logger.warning("  Chunk %d failed: %s", idx, exc)
            return []

    def _extract_all(self, text: str, source_name: str, doc_type: str = "Other") -> List[ObligationItem]:
        """Synchronous extraction — meant to be called inside asyncio.to_thread."""
        chunks = self._chunk_text(text)
        logger.info("Extracting from %d chunk(s) for '%s' (type=%s)", len(chunks), source_name, doc_type)
        all_obligations: List[ObligationItem] = []
        for i, chunk in enumerate(chunks):
            all_obligations.extend(self._extract_chunk(chunk, source_name, i + 1, doc_type=doc_type))
        return all_obligations

    # ── consolidation ──────────────────────────────────────────────────────────

    CONSOLIDATE_BATCH = 40  # max obligations per consolidation call

    def _consolidate(self, obligations: List[ObligationItem]) -> List[ObligationItem]:
        if len(obligations) <= 5:
            return self._assign_ids(obligations)

        logger.info("Consolidating %d raw obligations", len(obligations))
        obligations_json = json.dumps(
            [o.model_dump() for o in obligations],
            indent=2,
            ensure_ascii=False,
        )
        result = self._consolidator(obligations_json=obligations_json)
        consolidated = result.consolidated or obligations
        logger.info("Consolidated to %d obligations", len(consolidated))
        return self._assign_ids(consolidated)

    MAX_CONSOLIDATE_PASSES = 3

    def _consolidate_large(
        self,
        obligations: List[ObligationItem],
        _pass: int = 1,
        reporter: Optional["ProgressReporter"] = None,
    ) -> List[ObligationItem]:
        def emit(msg: str, **kw):
            print(msg, flush=True)
            if reporter:
                reporter.update(msg, stage="consolidate", consolidate_pass=_pass, **kw)

        if len(obligations) <= self.CONSOLIDATE_BATCH:
            return self._consolidate(obligations)

        batches = [
            obligations[i : i + self.CONSOLIDATE_BATCH]
            for i in range(0, len(obligations), self.CONSOLIDATE_BATCH)
        ]
        total = len(batches)
        emit(f"Pass {_pass}: {len(obligations)} obligations → {total} batches",
             total_batches=total, input_count=len(obligations))

        batch_results: List[ObligationItem] = []
        for idx, batch in enumerate(batches):
            try:
                consolidated = self._consolidate(batch)
                batch_results.extend(consolidated)
                emit(
                    f"Pass {_pass} batch {idx+1}/{total}: {len(batch)} → {len(consolidated)}",
                    batch=idx + 1, total_batches=total,
                    batch_input=len(batch), batch_output=len(consolidated),
                )
            except Exception as exc:
                logger.warning("Batch %d failed: %s", idx + 1, exc)
                batch_results.extend(batch)
                emit(f"Pass {_pass} batch {idx+1}/{total}: ERROR — kept raw",
                     batch=idx + 1, total_batches=total, error=str(exc))

        emit(f"Pass {_pass} done: {len(obligations)} → {len(batch_results)} obligations",
             input_count=len(obligations), output_count=len(batch_results))

        if len(batch_results) <= self.CONSOLIDATE_BATCH:
            return self._consolidate(batch_results)

        # Stop if we've hit the pass limit or converged (< 2% reduction)
        reduction = (len(obligations) - len(batch_results)) / len(obligations)
        if _pass >= self.MAX_CONSOLIDATE_PASSES or reduction < 0.02:
            emit(f"Consolidation converged after {_pass} passes ({reduction:.1%} reduction)")
            return self._assign_ids(batch_results)

        return self._consolidate_large(batch_results, _pass=_pass + 1, reporter=reporter)

    def _assign_ids(self, obligations: List[ObligationItem]) -> List[ObligationItem]:
        for i, obl in enumerate(obligations, 1):
            obl.obligation_id = f"OBL-{i:03d}"
        return obligations
