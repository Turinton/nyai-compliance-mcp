import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from pydantic import BaseModel

from .base_tool import BaseTool, ToolResult

logger = logging.getLogger(__name__)

EMBED_MODEL = "text-embedding-3-large"
AUTO_MATCH_THRESHOLD = 0.88
LLM_VERIFY_THRESHOLD = 0.65   # below this, top-3 still go to LLM; nothing is silently dropped
MAX_PARALLEL_VERIFICATIONS = 8
EMBED_BATCH_SIZE = 100


# ── Data models ────────────────────────────────────────────────────────────────

class XlsObligation(BaseModel):
    row_idx: int                # 1-based Excel row number
    text: str
    raw_row: Dict[str, Any] = {}


class GeneratedObligation(BaseModel):
    obligation_id: str
    title: str
    description: str
    source_citation: str
    obligation_type: str
    frequency: str
    deadline: str
    responsible_party: str
    penalty: str

    @property
    def full_text(self) -> str:
        return f"{self.title}. {self.description}"


class MatchResult(BaseModel):
    xls_idx: int        # 0-based index into xls_obligations list
    gen_idx: int        # 0-based index into generated_obligations list
    similarity: float
    method: str         # "auto" | "llm_verified"
    llm_reasoning: str = ""


# ── DSPy signatures ────────────────────────────────────────────────────────────

def _build_dspy_programs():
    import dspy

    class VerifyObligationMatch(dspy.Signature):
        """
        You are a legal compliance analyst. Determine if two obligation descriptions refer to the same compliance requirement.
        Two obligations MATCH if they impose the SAME legal duty on the SAME type of entity, even if worded differently.
        They do NOT match if they cover different duties, different entities, or materially different scopes.
        When uncertain, prefer is_match=False to avoid false positives in compliance mapping.
        """
        xls_text: str = dspy.InputField(desc="Obligation text from the XLS checklist")
        gen_title: str = dspy.InputField(desc="Title of the generated obligation")
        gen_description: str = dspy.InputField(desc="Full description of the generated obligation")
        gen_citation: str = dspy.InputField(desc="Legal source citation of the generated obligation")
        org_context: str = dspy.InputField(desc="Organisation profile for context (empty string if not provided)")
        is_match: bool = dspy.OutputField(desc="True if both describe the same compliance requirement")
        reasoning: str = dspy.OutputField(desc="One-sentence explanation of the decision")

    class AssessRelevance(dspy.Signature):
        """
        You are a legal compliance analyst. Given an organisation's profile, determine if a compliance obligation
        is likely applicable to that organisation's operations. Be conservative — mark as relevant when uncertain.
        """
        org_profile: str = dspy.InputField(desc="Organisation profile: its business, sector, scale, and activities")
        obligation_title: str = dspy.InputField(desc="Obligation title")
        obligation_description: str = dspy.InputField(desc="Obligation description")
        responsible_party: str = dspy.InputField(desc="The entity class this obligation applies to")
        is_relevant: bool = dspy.OutputField(desc="True if this obligation likely applies to the organisation")
        reasoning: str = dspy.OutputField(desc="One-sentence explanation")

    return dspy.ChainOfThought(VerifyObligationMatch), dspy.ChainOfThought(AssessRelevance)


# ── Main tool ──────────────────────────────────────────────────────────────────

class MapObligationsTool(BaseTool):
    def __init__(self):
        super().__init__(
            name="mcp_map_obligations",
            description=(
                "Compare obligations from an XLS checklist against AI-generated obligations. "
                "Uses semantic embeddings + LLM verification to identify matches, gaps, and "
                "organisation-specific relevance. Outputs a multi-sheet XLSX report."
            ),
            category="compliance",
        )
        self._verify_prog = None
        self._relevance_prog = None

    def _ensure_programs(self):
        if self._verify_prog is None:
            self._verify_prog, self._relevance_prog = _build_dspy_programs()

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "xls_path": {
                    "type": "string",
                    "description": "Path to the XLS/XLSX file containing pre-existing obligations"
                },
                "generated_path": {
                    "type": "string",
                    "description": "Path to _FINAL_obligations.json OR a folder containing it"
                },
                "org_profile": {
                    "type": "string",
                    "description": (
                        "Optional organisation profile text describing the entity's business, "
                        "sector, and activities. Used as LLM context during matching and to flag "
                        "relevant obligations in the 'Only in Generated' sheet."
                    )
                },
                "xls_obligation_col": {
                    "type": "string",
                    "description": (
                        "Column name or 0-based integer index for the obligation text column in XLS. "
                        "Auto-detected from header keywords if omitted."
                    )
                },
                "output_path": {
                    "type": "string",
                    "description": "Output XLSX path. Defaults to <generated_dir>/obligation_mapping.xlsx"
                }
            },
            "required": ["xls_path", "generated_path"]
        }

    async def execute_no_llm(self, arguments: Dict[str, Any]) -> ToolResult:
        return ToolResult(
            success=False,
            error="Obligation mapping requires LLM mode (embedding + verification).",
            mode_used="no_llm"
        )

    async def execute_with_llm(self, arguments: Dict[str, Any]) -> ToolResult:
        self._ensure_programs()

        xls_path = Path(arguments["xls_path"])
        generated_path = Path(arguments["generated_path"])
        org_profile: str = arguments.get("org_profile", "")
        xls_col_hint: Optional[str] = arguments.get("xls_obligation_col")
        output_path_arg: Optional[str] = arguments.get("output_path")

        # Resolve generated JSON path
        if generated_path.is_dir():
            candidates = list(generated_path.glob("_FINAL_obligations.json"))
            if not candidates:
                return ToolResult(success=False, error=f"No _FINAL_obligations.json in {generated_path}")
            generated_path = candidates[0]

        if not xls_path.exists():
            return ToolResult(success=False, error=f"XLS not found: {xls_path}")
        if not generated_path.exists():
            return ToolResult(success=False, error=f"Generated obligations not found: {generated_path}")

        output_path = Path(output_path_arg) if output_path_arg else generated_path.parent / "obligation_mapping.xlsx"

        # ── Load ───────────────────────────────────────────────────────────────
        xls_obligations = self._load_xls(xls_path, xls_col_hint)
        generated_obligations = self._load_generated(generated_path)

        if not xls_obligations:
            return ToolResult(success=False, error="No obligation rows found in XLS.")
        if not generated_obligations:
            return ToolResult(success=False, error="No obligations found in generated JSON.")

        logger.info("XLS: %d | Generated: %d", len(xls_obligations), len(generated_obligations))

        # ── Embed ──────────────────────────────────────────────────────────────
        xls_texts = [o.text for o in xls_obligations]
        gen_texts = [o.full_text for o in generated_obligations]

        logger.info("Embedding %d XLS + %d generated obligations...", len(xls_texts), len(gen_texts))
        xls_emb, gen_emb = await asyncio.gather(
            asyncio.to_thread(self._embed_batch, xls_texts),
            asyncio.to_thread(self._embed_batch, gen_texts),
        )

        sim_matrix = self._cosine_matrix(np.array(xls_emb), np.array(gen_emb))  # [n_xls, n_gen]

        # ── Split into auto-match and LLM-verify buckets ───────────────────────
        auto_matches: List[MatchResult] = []
        llm_queue: List[tuple] = []   # (xi, top3_gen_indices, top3_scores)

        for xi in range(len(xls_obligations)):
            sorted_gi = np.argsort(sim_matrix[xi])[::-1]
            best_gi = int(sorted_gi[0])
            best_score = float(sim_matrix[xi, best_gi])

            if best_score >= AUTO_MATCH_THRESHOLD:
                auto_matches.append(MatchResult(
                    xls_idx=xi, gen_idx=best_gi, similarity=best_score, method="auto"
                ))
            else:
                # Always verify: nothing is silently unmatched at this stage
                top3 = [(int(sorted_gi[k]), float(sim_matrix[xi, sorted_gi[k]])) for k in range(min(3, len(sorted_gi)))]
                llm_queue.append((xi, top3))

        xls_matched = {m.xls_idx for m in auto_matches}
        gen_matched = {m.gen_idx for m in auto_matches}

        logger.info("Auto-matched: %d | LLM-verify queue: %d", len(auto_matches), len(llm_queue))

        # ── LLM verification ───────────────────────────────────────────────────
        semaphore = asyncio.Semaphore(MAX_PARALLEL_VERIFICATIONS)
        llm_matches: List[MatchResult] = []

        async def verify_one(xi: int, top3: list) -> Optional[MatchResult]:
            async with semaphore:
                xls_obl = xls_obligations[xi]
                for gi, score in top3:
                    gen_obl = generated_obligations[gi]
                    result = await asyncio.to_thread(
                        self._verify_match, xls_obl.text, gen_obl, org_profile
                    )
                    if result["is_match"]:
                        logger.debug("LLM match: XLS[%d] ↔ %s (%.2f)", xi, gen_obl.obligation_id, score)
                        return MatchResult(
                            xls_idx=xi,
                            gen_idx=gi,
                            similarity=score,
                            method="llm_verified",
                            llm_reasoning=result["reasoning"]
                        )
            return None

        verify_results = await asyncio.gather(*[verify_one(xi, top3) for xi, top3 in llm_queue])
        for result in verify_results:
            if result is not None:
                llm_matches.append(result)
                xls_matched.add(result.xls_idx)
                gen_matched.add(result.gen_idx)

        all_matches = auto_matches + llm_matches

        # ── Unmatched lists ────────────────────────────────────────────────────
        only_in_xls = [xls_obligations[xi] for xi in range(len(xls_obligations)) if xi not in xls_matched]
        only_in_gen = [generated_obligations[gi] for gi in range(len(generated_obligations)) if gi not in gen_matched]

        logger.info(
            "Matched: %d (%d auto, %d LLM) | Only XLS: %d | Only Generated: %d",
            len(all_matches), len(auto_matches), len(llm_matches), len(only_in_xls), len(only_in_gen)
        )

        # ── Org relevance pass on unmatched generated obligations ──────────────
        gen_relevance: Dict[str, Dict] = {}
        if org_profile and only_in_gen:
            logger.info("Assessing org relevance for %d unmatched generated obligations...", len(only_in_gen))
            rel_results = await asyncio.gather(*[
                asyncio.to_thread(self._assess_relevance, org_profile, o)
                for o in only_in_gen
            ])
            for o, rel in zip(only_in_gen, rel_results):
                gen_relevance[o.obligation_id] = rel

        # ── Write XLSX ─────────────────────────────────────────────────────────
        await asyncio.to_thread(
            self._write_xlsx,
            output_path,
            xls_obligations,
            generated_obligations,
            all_matches,
            only_in_xls,
            only_in_gen,
            gen_relevance,
        )

        n_auto = len(auto_matches)
        n_llm = len(llm_matches)
        n_relevant = sum(1 for r in gen_relevance.values() if r.get("is_relevant")) if gen_relevance else None

        return ToolResult(
            success=True,
            data={
                "output_path": str(output_path),
                "xls_total": len(xls_obligations),
                "generated_total": len(generated_obligations),
                "matched_auto": n_auto,
                "matched_llm_verified": n_llm,
                "total_matched": n_auto + n_llm,
                "only_in_xls": len(only_in_xls),
                "only_in_generated": len(only_in_gen),
                "only_in_generated_relevant_to_org": n_relevant,
            },
            summary=(
                f"Mapped {n_auto + n_llm}/{len(xls_obligations)} XLS obligations "
                f"({n_auto} auto-matched, {n_llm} LLM-verified). "
                f"{len(only_in_xls)} unmatched in XLS, {len(only_in_gen)} only in generated"
                + (f" ({n_relevant} relevant to org)." if n_relevant is not None else ".")
                + f" Output: {output_path}"
            ),
            mode_used="with_llm",
        )

    # ── Data loading ───────────────────────────────────────────────────────────

    def _load_xls(self, path: Path, col_hint: Optional[str]) -> List[XlsObligation]:
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))
        wb.close()

        if not rows:
            return []

        header = rows[0]
        col_idx = self._detect_obligation_col(header, col_hint)
        logger.info("XLS obligation column: index %d ('%s')", col_idx, header[col_idx] if col_idx < len(header) else "?")

        results = []
        for row_num, row in enumerate(rows[1:], start=2):
            if col_idx >= len(row):
                continue
            val = row[col_idx]
            if not val or not str(val).strip():
                continue
            raw = {str(header[i]): row[i] for i in range(min(len(header), len(row)))}
            results.append(XlsObligation(row_idx=row_num, text=str(val).strip(), raw_row=raw))

        return results

    def _detect_obligation_col(self, header: tuple, col_hint: Optional[str]) -> int:
        if col_hint is not None:
            try:
                return int(col_hint)
            except ValueError:
                for i, h in enumerate(header):
                    if h and str(h).strip().lower() == col_hint.strip().lower():
                        return i
                raise ValueError(f"Column '{col_hint}' not found in XLS header: {list(header)}")

        KEYWORDS = ["obligation", "requirement", "compliance", "duty", "provision", "regulation", "rule"]
        for i, h in enumerate(header):
            if h and any(kw in str(h).lower() for kw in KEYWORDS):
                return i
        return 0

    def _load_generated(self, path: Path) -> List[GeneratedObligation]:
        with open(path) as f:
            data = json.load(f)
        return [GeneratedObligation(**o) for o in data.get("obligations", [])]

    # ── Embedding ──────────────────────────────────────────────────────────────

    def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        from openai import OpenAI
        client = OpenAI()
        all_embeddings: List[List[float]] = []
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[i : i + EMBED_BATCH_SIZE]
            response = client.embeddings.create(model=EMBED_MODEL, input=batch)
            all_embeddings.extend(e.embedding for e in response.data)
        return all_embeddings

    def _cosine_matrix(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a_norm = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
        b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
        return a_norm @ b_norm.T

    # ── LLM calls ──────────────────────────────────────────────────────────────

    def _verify_match(self, xls_text: str, gen_obl: GeneratedObligation, org_profile: str) -> Dict:
        result = self._verify_prog(
            xls_text=xls_text,
            gen_title=gen_obl.title,
            gen_description=gen_obl.description,
            gen_citation=gen_obl.source_citation,
            org_context=org_profile or "",
        )
        return {"is_match": bool(result.is_match), "reasoning": str(result.reasoning)}

    def _assess_relevance(self, org_profile: str, gen_obl: GeneratedObligation) -> Dict:
        result = self._relevance_prog(
            org_profile=org_profile,
            obligation_title=gen_obl.title,
            obligation_description=gen_obl.description,
            responsible_party=gen_obl.responsible_party,
        )
        return {"is_relevant": bool(result.is_relevant), "reasoning": str(result.reasoning)}

    # ── XLSX output ────────────────────────────────────────────────────────────

    def _write_xlsx(
        self,
        output_path: Path,
        xls_obligations: List[XlsObligation],
        generated_obligations: List[GeneratedObligation],
        all_matches: List[MatchResult],
        only_in_xls: List[XlsObligation],
        only_in_gen: List[GeneratedObligation],
        gen_relevance: Dict[str, Dict],
    ) -> None:
        wb = Workbook()

        n_auto = sum(1 for m in all_matches if m.method == "auto")
        n_llm = sum(1 for m in all_matches if m.method == "llm_verified")
        n_relevant = sum(1 for r in gen_relevance.values() if r.get("is_relevant")) if gen_relevance else None

        # ── Summary ────────────────────────────────────────────────────────────
        ws = wb.active
        ws.title = "Summary"
        self._header_row(ws, ["Metric", "Count"], "4472C4")
        summary_rows = [
            ("XLS obligations", len(xls_obligations)),
            ("Generated obligations", len(generated_obligations)),
            ("Matched — auto (cosine ≥ 0.88)", n_auto),
            ("Matched — LLM verified", n_llm),
            ("Total matched", len(all_matches)),
            ("Only in XLS (unmatched)", len(only_in_xls)),
            ("Only in Generated (all)", len(only_in_gen)),
        ]
        if n_relevant is not None:
            summary_rows.append(("Only in Generated (relevant to org)", n_relevant))
        for row in summary_rows:
            ws.append(row)
        ws.column_dimensions["A"].width = 44
        ws.column_dimensions["B"].width = 12

        # ── Common (matched) ───────────────────────────────────────────────────
        ws_c = wb.create_sheet("Common")
        self._header_row(ws_c, [
            "XLS Row", "XLS Obligation",
            "Generated ID", "Generated Title", "Generated Description",
            "Source Citation", "Similarity", "Match Method", "LLM Reasoning"
        ], "70AD47")
        for m in sorted(all_matches, key=lambda m: m.xls_idx):
            xls_obl = xls_obligations[m.xls_idx]
            gen_obl = generated_obligations[m.gen_idx]
            ws_c.append([
                xls_obl.row_idx,
                xls_obl.text,
                gen_obl.obligation_id,
                gen_obl.title,
                gen_obl.description,
                gen_obl.source_citation,
                round(m.similarity, 4),
                m.method,
                m.llm_reasoning,
            ])
        self._col_widths(ws_c, [8, 55, 12, 40, 60, 50, 10, 14, 40])

        # ── Only in XLS ────────────────────────────────────────────────────────
        ws_x = wb.create_sheet("Only in XLS")
        self._header_row(ws_x, ["XLS Row", "XLS Obligation"], "C00000")
        for obl in only_in_xls:
            ws_x.append([obl.row_idx, obl.text])
        self._col_widths(ws_x, [8, 75])

        # ── Only in Generated ──────────────────────────────────────────────────
        ws_g = wb.create_sheet("Only in Generated")
        gen_headers = [
            "Generated ID", "Title", "Description",
            "Obligation Type", "Frequency", "Source Citation",
            "Responsible Party", "Penalty",
        ]
        if gen_relevance:
            gen_headers += ["Relevant to Org?", "Relevance Reasoning"]
        self._header_row(ws_g, gen_headers, "ED7D31")
        for obl in only_in_gen:
            rel = gen_relevance.get(obl.obligation_id, {})
            row = [
                obl.obligation_id,
                obl.title,
                obl.description,
                obl.obligation_type,
                obl.frequency,
                obl.source_citation,
                obl.responsible_party,
                obl.penalty,
            ]
            if gen_relevance:
                row += [
                    "Yes" if rel.get("is_relevant") else "No",
                    rel.get("reasoning", ""),
                ]
            ws_g.append(row)
        self._col_widths(ws_g, [12, 40, 60, 15, 12, 50, 40, 30, 15, 40])

        wb.save(output_path)
        logger.info("XLSX saved: %s", output_path)

    # ── XLSX helpers ───────────────────────────────────────────────────────────

    def _header_row(self, ws, headers: List[str], color: str) -> None:
        ws.append(headers)
        fill = PatternFill(fill_type="solid", fgColor=color)
        font = Font(bold=True, color="FFFFFF")
        for cell in ws[1]:
            cell.font = font
            cell.fill = fill
            cell.alignment = Alignment(wrap_text=True)

    def _col_widths(self, ws, widths: List[int]) -> None:
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        for i, w in enumerate(widths):
            if i < len(letters):
                ws.column_dimensions[letters[i]].width = w
