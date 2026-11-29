"""Start the MCP server the way Claude Desktop would (stdio) and call it once.

    python -m scripts.mcp_smoke                  # lists tools, searches for patient 1
    python -m scripts.mcp_smoke --match          # also runs match_trials (k=3)

Patient 1's rewrite and embeddings are cached from Session 5, so the search uses no quota.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from mcp import Client, StdioServerParameters

from trialmatch.config import REPO_ROOT
from trialmatch.trec import load_topics


async def run(match: bool) -> None:
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "trialmatch.mcp_server"], cwd=str(REPO_ROOT)
    )
    note = load_topics()["1"]
    async with Client(server) as client:
        tools = await client.list_tools()
        print("Tools:", ", ".join(t.name for t in tools.tools))

        result = await client.call_tool("search_trials", {"note": note, "k": 5})
        data = result.structured_content
        print("\nsearch_trials → likely:", ", ".join(data["likely_conditions"]))
        for t in data["trials"]:
            print(f"  {t['nct_id']}  {t['title'][:70]}")

        first = data["trials"][0]["nct_id"]
        resource = await client.read_resource(f"trial://{first}")
        rules = json.loads(resource.contents[0].text)["rules"]
        print(f"\ntrial://{first} → {len(rules)} rules, first: {rules[0]['text'][:80]}")

        if match:
            result = await client.call_tool("match_trials", {"note": note, "k": 3})
            for r in result.structured_content["results"]:
                print(f"  {r['label']:<12} {r['nct_id']}  review={r['needs_review']}")
    print("\nMCP server works over stdio.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--match", action="store_true")
    asyncio.run(run(parser.parse_args().match))


if __name__ == "__main__":
    main()
