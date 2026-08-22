"""
generate_bylaw_urls_template.py - Build/update data/bylaw_urls.json

Populates every real doc_title currently in the collection as a key,
with an empty string value ready to be filled in with the actual
CivicWeb document URL whenever you have one.

Safe to re-run any time the corpus changes (e.g. after adding more
bylaws) -- it only ADDS new doc_titles it hasn't seen before, and never
touches or overwrites URLs you've already filled in.

Usage:
    python3 generate_bylaw_urls_template.py
"""

import json
from pathlib import Path
from embed import get_collection

DATA_DIR = Path(__file__).parent.parent / "data"
URLS_FILE = DATA_DIR / "bylaw_urls.json"


def main():
    collection = get_collection()
    all_meta = collection.get(include=["metadatas"])["metadatas"]
    doc_titles = sorted({m["doc_title"] for m in all_meta if "doc_title" in m})

    existing = {}
    if URLS_FILE.exists():
        try:
            existing = json.loads(URLS_FILE.read_text())
        except Exception:
            print("  [WARN] Existing bylaw_urls.json couldn't be parsed -- starting fresh.")

    added = 0
    for title in doc_titles:
        if title not in existing:
            existing[title] = ""
            added += 1

    DATA_DIR.mkdir(exist_ok=True)
    URLS_FILE.write_text(json.dumps(existing, indent=2, sort_keys=True))

    filled = sum(1 for v in existing.values() if v)
    print(f"Wrote {len(existing)} entries to {URLS_FILE}")
    print(f"  {added} new doc_titles added (empty, ready to fill in)")
    print(f"  {filled} already have a URL filled in")
    print(f"  {len(existing) - filled} still empty (using the fallback link for now)")


if __name__ == "__main__":
    main()