"""
Document classifier — pre-pass before obligation extraction.

Classifies each legal JSON in an act folder as:
  base                — Primary legislation (Act, main Rules, official Guidelines)
  amendment           — Official amendment to a base document
  corrigendum         — Official correction/errata to a base document
  gazette_notification — Gazette notification activating provisions or making declarations
  third_party_analysis — Law firm / think tank / NGO commentary (not authoritative)
  other               — Administrative/internal rules with no private-party obligations

Produces a document_map that downstream extraction uses to:
  - Skip non-authoritative and non-obligation-bearing docs
  - Merge amendments into their base doc before extracting
  - Pass the correct doc_type to the LLM extractor
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel

logger = logging.getLogger(__name__)

# ── Data models ────────────────────────────────────────────────────────────────

class DocumentInfo(BaseModel):
    relative_path: str          # e.g. "Acts/Consumer_Protection_Act_2019_IndiaCode.json"
    doc_class: str              # base | amendment | corrigendum | gazette_notification | third_party_analysis | other
    actual_doc_type: str        # correct doc type for extractor: Act | Rules | Guidelines | Advisory | Notification | Amendment | Corrigendum | Annual Report | Other
    amends: str                 # stem of base doc being amended/corrected, or ""
    merge_with: str             # stem of base doc to merge text with before extraction, or ""
    is_authoritative: bool      # True = official government/regulatory document
    should_extract: bool        # True = extract obligations directly from this doc
    reasoning: str              # one-sentence explanation


DocumentMap = Dict[str, DocumentInfo]   # relative_path → DocumentInfo


# ── DSPy signature ─────────────────────────────────────────────────────────────

def _build_classifier_program():
    import dspy

    class ClassifyLegalDocument(dspy.Signature):
        """
        Classify a legal document for obligation extraction pre-processing.

        doc_class rules:
          base                — Primary legislation or regulation: the main Act text, official standalone
                                Rules (not amendments), official Guidelines issued by the regulator,
                                official Advisories. These are the authoritative source of obligations.
          amendment           — An official government amendment to an existing base document.
                                Title/summary typically says "Amendment Rules" or "amends Rule X of...".
          corrigendum         — An official correction of a drafting error in an existing document.
          gazette_notification — A gazette notification that brings provisions into force, constitutes
                                 a body, or makes a declaration. Does not itself create new obligations.
          third_party_analysis — Commentary, alert, analysis, guide, or summary authored by a law firm,
                                 consulting firm, think tank, NGO, or any non-government entity.
                                 Look for: law firm names, "legal analysis", "legal alert", "not an official
                                 government notification", "disclaimer", "informational purposes only".
          other               — Administrative/internal rules about staff, salaries, recruitment,
                                internal procedures of regulatory bodies. No private-party obligations.

        should_extract rules:
          base                → True
          amendment           → False (will be merged into its base document's text before extraction)
          corrigendum         → False (will be merged into its base document's text before extraction)
          gazette_notification → False (activates existing provisions; does not create new ones)
          third_party_analysis → False (not an authoritative source of obligations)
          other               → False unless it clearly imposes duties on private regulated parties

        actual_doc_type must be one of:
          Act | Rules | Guidelines | Advisory | Notification | Amendment | Corrigendum | Annual Report | Other
          Use the document's own metadata (doc_type field, summary) not the folder name.
          Example: a document in a "Notifications" folder with doc_type="Rules" → actual_doc_type="Rules"

        amends / merge_with: if doc_class is amendment or corrigendum, look at all_documents_in_folder
          and identify the filename stem of the base document it modifies. Both fields should be the same.
          Leave empty string if not applicable or if the base document is not in the folder.
        """
        filename: str = dspy.InputField(
            desc="Filename (stem) of the document being classified"
        )
        document_excerpt: str = dspy.InputField(
            desc=(
                "Key metadata extracted from the document JSON: "
                "doc_type, issuing_authority, type_specific_metadata (first 400 chars), "
                "and summary (first 300 chars). This is the primary signal for classification."
            )
        )
        all_documents_in_folder: str = dspy.InputField(
            desc=(
                "JSON array of all document filename stems in this act folder. "
                "Use this to identify which base document an amendment/corrigendum modifies."
            )
        )

        doc_class: str = dspy.OutputField(
            desc="Exactly one of: base | amendment | corrigendum | gazette_notification | third_party_analysis | other"
        )
        actual_doc_type: str = dspy.OutputField(
            desc="Exactly one of: Act | Rules | Guidelines | Advisory | Notification | Amendment | Corrigendum | Annual Report | Other"
        )
        amends: str = dspy.OutputField(
            desc="Filename stem of the base document this amends/corrects. Empty string if not applicable."
        )
        merge_with: str = dspy.OutputField(
            desc="Same as amends. Empty string if not applicable."
        )
        is_authoritative: bool = dspy.OutputField(
            desc="True only if this is an official government/regulatory document."
        )
        should_extract: bool = dspy.OutputField(
            desc="True if obligations should be extracted directly from this document."
        )
        reasoning: str = dspy.OutputField(
            desc="One sentence explaining the classification decision."
        )

    return dspy.ChainOfThought(ClassifyLegalDocument)


# ── Excerpt builder ────────────────────────────────────────────────────────────

def _build_excerpt(jf: Path) -> str:
    """Extract a compact, classification-relevant excerpt from a legal JSON file."""
    try:
        data = json.loads(jf.read_text(encoding="utf-8"))
    except Exception:
        return f"filename: {jf.stem}"

    if not isinstance(data, dict):
        return f"filename: {jf.stem}"

    parts: List[str] = []

    for field in ("act_title", "doc_type", "issuing_authority", "tier", "date_issued"):
        val = data.get(field)
        if val:
            parts.append(f"{field}: {val}")

    # type_specific_metadata is the most discriminating field
    tsm = data.get("type_specific_metadata") or ""
    if tsm:
        parts.append(f"type_specific_metadata: {str(tsm)[:400]}")

    summary = data.get("summary") or ""
    if summary:
        parts.append(f"summary: {str(summary)[:300]}")

    # File path gives subfolder context (e.g. ".../Amendments/...")
    fp = data.get("file_path") or ""
    if fp:
        parts.append(f"file_path: {fp}")

    return "\n".join(parts) if parts else f"filename: {jf.stem}"


# ── Classifier ─────────────────────────────────────────────────────────────────

class DocumentClassifier:
    def __init__(self):
        self._program = None

    def _ensure_program(self):
        if self._program is None:
            self._program = _build_classifier_program()

    def classify_one(
        self,
        jf: Path,
        relative_path: str,
        all_stems: List[str],
    ) -> DocumentInfo:
        """Classify a single document. Synchronous — safe to call from asyncio.to_thread."""
        self._ensure_program()

        excerpt = _build_excerpt(jf)
        all_docs_json = json.dumps(all_stems, ensure_ascii=False)

        try:
            result = self._program(
                filename=jf.stem,
                document_excerpt=excerpt,
                all_documents_in_folder=all_docs_json,
            )
            return DocumentInfo(
                relative_path=relative_path,
                doc_class=_normalise_doc_class(result.doc_class),
                actual_doc_type=_normalise_actual_doc_type(result.actual_doc_type),
                amends=result.amends or "",
                merge_with=result.merge_with or "",
                is_authoritative=bool(result.is_authoritative),
                should_extract=bool(result.should_extract),
                reasoning=result.reasoning or "",
            )
        except Exception as exc:
            logger.warning("Classification failed for %s: %s", jf.name, exc)
            return _fallback_classify(jf, relative_path)

    def classify_all(
        self,
        json_files: List[Tuple[str, Path]],
    ) -> DocumentMap:
        """
        Classify all documents in the act folder. Sequential — call from asyncio.to_thread.
        Returns map of relative_path → DocumentInfo.
        """
        self._ensure_program()
        all_stems = [jf.stem for _, jf in json_files]
        doc_map: DocumentMap = {}

        for doc_type, jf in json_files:
            relative_path = f"{doc_type}/{jf.name}"
            info = self.classify_one(jf, relative_path, all_stems)
            doc_map[relative_path] = info
            status = "✓ extract" if info.should_extract else "✗ skip   "
            print(
                f"  [{status}] {relative_path}\n"
                f"            class={info.doc_class}  doc_type={info.actual_doc_type}"
                + (f"  amends={info.amends}" if info.amends else "")
                + f"\n            {info.reasoning}",
                flush=True,
            )

        return doc_map

    # ── Persistence ────────────────────────────────────────────────────────────

    @staticmethod
    def save_map(doc_map: DocumentMap, output_path: Path) -> None:
        output_path.write_text(
            json.dumps(
                {k: v.model_dump() for k, v in doc_map.items()},
                indent=2,
                ensure_ascii=False,
            )
        )

    @staticmethod
    def load_map(map_path: Path) -> DocumentMap:
        raw = json.loads(map_path.read_text(encoding="utf-8"))
        return {k: DocumentInfo(**v) for k, v in raw.items()}

    # ── Extraction groups ──────────────────────────────────────────────────────

    @staticmethod
    def build_extraction_groups(
        doc_map: DocumentMap,
        json_files: List[Tuple[str, Path]],
    ) -> List[Dict[str, Any]]:
        """
        Returns extraction groups. Each group:
          {
            "primary"    : (doc_type, jf),          # base document
            "amendments" : [(doc_type, jf), ...],   # amendment/corrigendum docs to merge in
            "source_name": str,                      # human label for source_citation
            "doc_type"   : str,                      # actual_doc_type for extractor posture
          }
        Only base docs with should_extract=True are included.
        Amendment/corrigendum docs are merged into their base group (not extracted separately).
        """
        # Build lookups
        rel_to_file: Dict[str, Tuple[str, Path]] = {
            f"{doc_type}/{jf.name}": (doc_type, jf)
            for doc_type, jf in json_files
        }
        stem_to_file: Dict[str, Tuple[str, Path]] = {
            jf.stem: (doc_type, jf) for doc_type, jf in json_files
        }

        # base_stem → list of (doc_type, amendment_jf) to merge in
        amendments_for: Dict[str, List[Tuple[str, Path]]] = {}
        for rel_path, info in doc_map.items():
            if info.merge_with and info.merge_with in stem_to_file:
                amend_file = rel_to_file.get(rel_path)
                if amend_file:
                    amendments_for.setdefault(info.merge_with, []).append(amend_file)

        groups: List[Dict[str, Any]] = []
        for rel_path, info in doc_map.items():
            if not info.should_extract:
                continue
            primary = rel_to_file.get(rel_path)
            if not primary:
                continue
            _, jf = primary
            groups.append({
                "primary":     primary,
                "amendments":  amendments_for.get(jf.stem, []),
                "source_name": jf.stem.replace("_", " "),
                "doc_type":    info.actual_doc_type,
            })

        return groups


# ── Helpers ────────────────────────────────────────────────────────────────────

_VALID_DOC_CLASSES = {
    "base", "amendment", "corrigendum",
    "gazette_notification", "third_party_analysis", "other",
}
_VALID_ACTUAL_DOC_TYPES = {
    "Act", "Rules", "Guidelines", "Advisory",
    "Notification", "Amendment", "Corrigendum", "Annual Report", "Other",
}

def _normalise_doc_class(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    return s if s in _VALID_DOC_CLASSES else "other"

def _normalise_actual_doc_type(raw: Any) -> str:
    s = str(raw or "").strip()
    # case-insensitive match
    for valid in _VALID_ACTUAL_DOC_TYPES:
        if s.lower() == valid.lower():
            return valid
    return "Other"

def _fallback_classify(jf: Path, relative_path: str) -> DocumentInfo:
    """
    Deterministic fallback when the LLM call fails.
    Uses subfolder name and filename patterns as signals.
    """
    folder = jf.parent.parent.name.lower()

    DOC_CLASS_MAP = {
        "acts":          ("base",                  "Act",          True,  True),
        "rules":         ("base",                  "Rules",        True,  True),
        "guidelines":    ("base",                  "Guidelines",   True,  True),
        "advisories":    ("base",                  "Advisory",     True,  True),
        "amendments":    ("amendment",             "Amendment",    True,  False),
        "corrigendums":  ("corrigendum",           "Corrigendum",  True,  False),
        "notifications": ("gazette_notification",  "Notification", True,  False),
        "regulations":   ("other",                 "Other",        True,  False),
        "notices":       ("other",                 "Other",        True,  False),
        "orders":        ("other",                 "Other",        True,  False),
    }

    doc_class, actual_doc_type, is_auth, should_ex = DOC_CLASS_MAP.get(
        folder, ("other", "Other", True, False)
    )

    # Third-party heuristic: law firm names in filename
    tpa_signals = ("trilegal", "cyrilshroff", "primuspartners", "nls", "analysis")
    if any(s in jf.stem.lower() for s in tpa_signals):
        doc_class = "third_party_analysis"
        is_auth = False
        should_ex = False

    return DocumentInfo(
        relative_path=relative_path,
        doc_class=doc_class,
        actual_doc_type=actual_doc_type,
        amends="",
        merge_with="",
        is_authoritative=is_auth,
        should_extract=should_ex,
        reasoning=f"Fallback classification from folder='{folder}' and filename patterns.",
    )
