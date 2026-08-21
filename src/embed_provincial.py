"""
embed_provincial.py - Add BC provincial acts/regulations to the collection

Fetches every act in parse_provincial.KNOWN_ACTS and every regulation in
KNOWN_REGULATIONS, then embeds them into the same ChromaDB collection
that already holds the municipal bylaw chunks. Uses load_chunks() from
embed.py, which only embeds chunk IDs not already present -- so this is
safe to re-run, and doesn't touch or re-embed the existing municipal
content.

Usage:
    python3 embed_provincial.py
"""

from parse_provincial import KNOWN_ACTS, KNOWN_REGULATIONS, parse_known_act, parse_known_regulation, check_provincial_updates
from embed import load_chunks


def main():
    all_chunks = []

    print(f"Fetching {len(KNOWN_ACTS)} provincial acts...\n")
    for name in KNOWN_ACTS:
        chunks = parse_known_act(name)
        all_chunks.extend(chunks)

    print(f"\nFetching {len(KNOWN_REGULATIONS)} provincial regulations...\n")
    for name in KNOWN_REGULATIONS:
        chunks = parse_known_regulation(name)
        all_chunks.extend(chunks)

    print(f"\nTotal provincial chunks: {len(all_chunks)}")
    print("\nLoading into ChromaDB (incremental -- won't touch existing municipal chunks)...")
    load_chunks(all_chunks, reset=False)

        # Establish the update-check baseline -- without this, the first real
    # `main.py --update` run finds no prior hash for anything and treats
    # every act/regulation as "changed", forcing an unnecessary full
    # delete-and-re-embed (real Cohere API cost) even though nothing
    # actually changed. check_provincial_updates() only fetches + hashes
    # + saves here; no embedding happens as a side effect of calling it.
    print("\nSaving update-check baseline...")
    check_provincial_updates()
    print("Done.")


if __name__ == "__main__":
    main()