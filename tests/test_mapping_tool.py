"""
Test runner for Tool 2 (mcp_map_obligations).

Usage:
    # With a real XLS:
    .venv/bin/python tests/test_mapping_tool.py /path/to/obligations.xlsx

    # Smoke test — generates a synthetic XLS from the FINAL obligations:
    .venv/bin/python tests/test_mapping_tool.py --smoke

    # With an org profile:
    .venv/bin/python tests/test_mapping_tool.py --smoke --org "We are an e-commerce marketplace operating in India."
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from app.interfaces.mcp.dspy.config import ensure_dspy_configured
ensure_dspy_configured()

FINAL_JSON = ROOT / "tests/output_consumer_protection/_FINAL_obligations.json"
SMOKE_XLS = ROOT / "tests/output_consumer_protection/_smoke_test_obligations.xlsx"
OUTPUT_XLSX = ROOT / "tests/output_consumer_protection/obligation_mapping.xlsx"


def create_smoke_xls(final_json: Path, out_path: Path, n_sample: int = 20, n_noise: int = 5) -> Path:
    """Create a synthetic XLS with n_sample real obligations + n_noise made-up ones."""
    import openpyxl

    with open(final_json) as f:
        data = json.load(f)
    obligations = data["obligations"]

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Obligations"
    ws.append(["ID", "Obligation", "Category", "Notes"])

    # Take every 14th obligation so they're spread across the document
    step = max(1, len(obligations) // n_sample)
    sampled = obligations[::step][:n_sample]
    for obl in sampled:
        ws.append([obl["obligation_id"], obl["title"] + ". " + obl["description"][:120], obl["obligation_type"], ""])

    # Add some noise obligations that won't match anything
    noise = [
        "All entities must file annual carbon footprint report with the Ministry of Environment.",
        "Banks shall maintain a minimum capital adequacy ratio of 11.5% at all times.",
        "Airlines operating domestic routes must provide free meal service on flights over 2 hours.",
        "Software companies must obtain ISO 27001 certification before processing personal data.",
        "Retail stores must ensure a minimum 500 sq ft of accessible space for persons with disabilities.",
    ]
    for i, n in enumerate(noise[:n_noise]):
        ws.append([f"NOISE-{i+1:02d}", n, "other", "not in generated"])

    wb.save(out_path)
    print(f"Smoke XLS created: {out_path} ({len(sampled)} real + {n_noise} noise obligations)")
    return out_path


async def run(xls_path: Path, org_profile: str = ""):
    from app.interfaces.mcp.tools.mapping_tools import MapObligationsTool

    tool = MapObligationsTool()
    args = {
        "xls_path": str(xls_path),
        "generated_path": str(FINAL_JSON),
    }
    if org_profile:
        args["org_profile"] = org_profile

    print(f"\nRunning mcp_map_obligations...")
    print(f"  XLS:       {xls_path}")
    print(f"  Generated: {FINAL_JSON}")
    if org_profile:
        print(f"  Org:       {org_profile[:80]}...")
    print()

    result = await tool.execute_with_llm(args)

    print("\n" + "=" * 60)
    if result.success:
        print("SUCCESS")
        print(result.summary)
        print()
        for k, v in result.data.items():
            print(f"  {k}: {v}")
    else:
        print("FAILED:", result.error)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("xls", nargs="?", help="Path to XLS/XLSX file")
    parser.add_argument("--smoke", action="store_true", help="Generate and run a smoke test XLS")
    parser.add_argument("--org", default="", help="Organisation profile text")
    args = parser.parse_args()

    if args.smoke:
        if not FINAL_JSON.exists():
            print(f"ERROR: Run step2 first — {FINAL_JSON} not found")
            sys.exit(1)
        xls_path = create_smoke_xls(FINAL_JSON, SMOKE_XLS)
    elif args.xls:
        xls_path = Path(args.xls)
    else:
        parser.print_help()
        sys.exit(1)

    asyncio.run(run(xls_path, args.org))


if __name__ == "__main__":
    main()
