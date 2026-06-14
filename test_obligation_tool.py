"""
Quick test: run create_obligations tool against Consumer Protection Act JSON files.
Usage:
    cd /Users/amodjoshi/Nyai/compliance-mcp
    python test_obligation_tool.py [json_file_path]

If no path is given, defaults to the ECommerce Rules 2020 JSON.
"""
import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env")

from app.interfaces.mcp.dspy.config import ensure_dspy_configured
from app.interfaces.mcp.tools.obligation_tools import CreateObligationsTool

BASE = Path("/Users/amodjoshi/Downloads/08_Consumer_Protection_Act_2019")

DEFAULT_FILE = BASE / "Notifications/json/Consumer_Protection_ECommerce_Rules_2020.json"


async def run(file_path: Path):
    print(f"\n{'='*70}")
    print(f"File : {file_path.name}")
    print(f"Size : {file_path.stat().st_size:,} bytes")
    print(f"{'='*70}\n")

    tool = CreateObligationsTool()
    result = await tool.execute(
        {
            "file_path": str(file_path),
            "source_name": file_path.stem.replace("_", " "),
        },
        mode="with_llm",
    )

    if not result.success:
        print(f"ERROR: {result.error}")
        return

    obligations = result.data.get("obligations", [])
    print(f"Summary  : {result.summary}")
    print(f"Total    : {result.data['total_count']} obligations\n")

    for obl in obligations:
        print(f"  [{obl['obligation_id']}] {obl['title']}")
        print(f"    Type       : {obl['obligation_type']}")
        print(f"    Frequency  : {obl['frequency']}")
        print(f"    Deadline   : {obl['deadline']}")
        print(f"    Responsible: {obl['responsible_party']}")
        print(f"    Citation   : {obl['source_citation']}")
        print(f"    Penalty    : {obl['penalty']}")
        print(f"    Desc       : {obl['description'][:200]}{'...' if len(obl['description']) > 200 else ''}")
        print()

    # Save output to JSON for inspection
    out_path = Path(__file__).parent / f"test_output_{file_path.stem}.json"
    out_path.write_text(json.dumps(result.data, indent=2, ensure_ascii=False))
    print(f"Full output saved to: {out_path}")


if __name__ == "__main__":
    ensure_dspy_configured()
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_FILE
    asyncio.run(run(target))
