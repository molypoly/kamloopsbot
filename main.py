"""
main.py - AskKamloops Entry Point
The single command you need to run this project.

Usage:
    python main.py              # smart startup, checks state, asks what to do
    python main.py --ask        # go straight to query mode
    python main.py --setup      # run full pipeline (scrape (PENDING) → parse → embed)
    python main.py --update     # check for bylaw updates only
    python main.py --stats      # show database stats and exit

Adapted from KelownaBot's main.py. Real change: scraper.py doesn't exist
for AskKamloops yet -- Kamloops' CivicWeb portal disallows automated
access site-wide (robots.txt: "User-agent: * / Disallow: /"), so live
municipal scraping is deliberately deferred pending a decision on how
to handle that (e.g. reaching out to the City for sanctioned access).
Every run_scraper() call site is wrapped so it fails with a clear,
friendly message instead of crashing with an ImportError -- the
provincial law update path (sync_provincial_law()) is unaffected and
fully functional, since it talks to BC's own government API, not
CivicWeb, and needs no changes at all.
"""

import os
import logging

logging.getLogger("chromadb").setLevel(logging.ERROR)

import sys
import json
import argparse
from pathlib import Path
from datetime import datetime, timedelta


# ── Paths ─────────────────────────────────────────────────────────────────────

BASE_DIR   = Path(__file__).parent
DOCS_DIR   = BASE_DIR / "docs"
DATA_DIR   = BASE_DIR / "data"
SRC_DIR    = BASE_DIR / "src"

# Add src/ to path so we can import the modules
sys.path.insert(0, str(SRC_DIR))


# ── Display Helpers ───────────────────────────────────────────────────────────

def header(title: str):
    print(f"\n{'═' * 60}")
    print(f"  {title}")
    print(f"{'═' * 60}\n")


def step(label: str):
    print(f"\n{'─' * 60}")
    print(f"  ▶  {label}")
    print(f"{'─' * 60}\n")


def ok(msg: str):
    print(f"  ✓  {msg}")


def warn(msg: str):
    print(f"  ⚠  {msg}")


def info(msg: str):
    print(f"  •  {msg}")


# ── State Checks ──────────────────────────────────────────────────────────────

def docs_exist() -> bool:
    """Are there any PDFs in the docs/ folder?"""
    return DOCS_DIR.exists() and any(DOCS_DIR.glob("*.pdf"))


def doc_count() -> int:
    if not DOCS_DIR.exists():
        return 0
    return len(list(DOCS_DIR.glob("*.pdf")))


def db_exists() -> bool:
    """Does the ChromaDB data directory exist with content?"""
    return DATA_DIR.exists() and any(DATA_DIR.iterdir())


def get_chunk_count() -> int:
    """Return how many chunks are in the vector DB, or 0 if DB doesn't exist."""
    try:
        import chromadb
        from embed import CHROMA_SETTINGS
        client = chromadb.PersistentClient(path=str(DATA_DIR), settings=CHROMA_SETTINGS)
        collection = client.get_collection(name="kamloops_bylaws")
        return collection.count()
    except Exception:
        return 0


def get_last_scrape_date() -> str:
    """Return the date of the last scrape from the log file."""
    log_file = DATA_DIR / "scraper_log.json"
    if not log_file.exists():
        return "never"
    try:
        log = json.loads(log_file.read_text())
        if not log:
            return "never"
        last = log[-1]["timestamp"]
        dt = datetime.fromisoformat(last)
        return dt.strftime("%Y-%m-%d at %I:%M %p")
    except Exception:
        return "unknown"


# ── Stats Display ─────────────────────────────────────────────────────────────

def show_stats():
    header("AskKamloops : Database Stats")

    # Docs
    count = doc_count()
    if count:
        ok(f"{count} bylaw PDFs downloaded in docs/")
        for pdf in sorted(DOCS_DIR.glob("*.pdf")):
            size_kb = pdf.stat().st_size // 1024
            print(f"       {pdf.name} ({size_kb:,} KB)")
    else:
        warn("No PDFs found in docs/")

    # Vector DB
    print()
    chunks = get_chunk_count()
    if chunks:
        ok(f"{chunks:,} chunks indexed in ChromaDB")
    else:
        warn("Vector database is empty or not built yet")

    # Last scrape
    print()
    last = get_last_scrape_date()
    info(f"Last scrape: {last} (municipal scraping not set up yet -- see module docstring)")

    # API keys
    print()
    from dotenv import load_dotenv
    load_dotenv()
    cohere_key = os.environ.get("COHERE_API_KEY")
    anthropic_key = os.environ.get("ANTHROPIC_API_KEY")
    ok("Cohere API key set") if cohere_key else warn("COHERE_API_KEY not set in .env")
    ok("Anthropic API key set") if anthropic_key else warn("ANTHROPIC_API_KEY not set in .env")


# ── Pipeline Steps ────────────────────────────────────────────────────────────

def run_scraper(force: bool = False) -> list[str]:
    """
    Download/update municipal bylaws. Returns list of updated filenames.

    scraper.py doesn't exist for AskKamloops yet -- Kamloops' CivicWeb
    portal disallows automated access site-wide, so this is deliberately
    deferred. Fails with a clear message instead of crashing, so every
    caller (smart_startup, --setup, --update) can keep working around it.
    """
    try:
        from scraper import check_and_update
    except ImportError:
        warn("Municipal bylaw scraping isn't set up yet for AskKamloops.")
        info("Kamloops' CivicWeb portal disallows automated access (robots.txt).")
        info("For now, add/update PDFs manually in docs/, then run: python main.py --setup")
        return []
    return check_and_update(force=force)


def run_embed(reset: bool = False):
    """Parse PDFs and provincial acts, then embed everything into ChromaDB."""
    from parse import parse_all_docs
    from parse_provincial import parse_known_act, parse_known_regulation
    from embed import load_chunks

    step("Parsing PDFs...")
    chunks = parse_all_docs()

    step("Parsing provincial acts...")
    chunks.extend(parse_known_act("Motor Vehicle Act"))
    chunks.extend(parse_known_act("Residential Tenancy Act"))
    chunks.extend(parse_known_act("Strata Property Act"))
    chunks.extend(parse_known_act("Manufactured Home Park Tenancy Act"))

    step("Parsing provincial regulations...")
    chunks.extend(parse_known_regulation("Motor Vehicle Act Regulations"))

    if not chunks:
        warn("No chunks produced, check your docs/ folder.")
        return

    step("Embedding into ChromaDB...")
    load_chunks(chunks, reset=reset)

def delete_provincial_chunks(doc_title: str):
    """Delete all existing chunks for a provincial act/regulation by
    doc_title before re-embedding it — load_chunks(reset=False) only
    skips IDs it's already seen, it never removes stale ones on its own,
    and provincial chunk IDs are positional, not content-based, so a
    changed act would otherwise silently keep its old text forever."""
    from embed import get_collection
    collection = get_collection()
    collection.delete(where={"doc_title": doc_title})


def sync_provincial_law() -> list[tuple[str, str]]:
    """Check all known provincial acts/regulations for real content
    changes, and re-embed only the ones that actually changed."""
    from parse_provincial import check_provincial_updates, parse_known_act, parse_known_regulation
    from embed import load_chunks

    changed = check_provincial_updates()
    if not changed:
        return []

    for name, kind in changed:
        warn(f"Provincial {kind} changed: {name} — re-embedding...")
        delete_provincial_chunks(name)
        chunks = parse_known_act(name) if kind == "act" else parse_known_regulation(name)
        load_chunks(chunks, reset=False)

    return changed


def run_query():
    """Start the interactive query loop."""
    from query import query

    header("AskKamloops : Ask Anything About Kamloops Bylaws")
    print("  Type your question and press Enter.")
    print("  Type 'quit' or 'exit' to stop.\n")

    history = []
    while True:
        try:
            question = input("  You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n  Goodbye!\n")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("\n  Goodbye!\n")
            break

        _, history = query(question, history)
        print(f"\n{'─' * 60}\n")


# ── Smart Startup ─────────────────────────────────────────────────────────────

def smart_startup():
    """
    Check the current state of the project and guide the user
    through whatever step is needed next.
    """
    header("AskKamloops")

    # ── Check API keys ────────────────────────────────────────────────────────
    from dotenv import load_dotenv
    load_dotenv()
    if not os.environ.get("COHERE_API_KEY") or not os.environ.get("ANTHROPIC_API_KEY"):
        warn("Missing API keys, check your .env file.")
        print("  COHERE_API_KEY and ANTHROPIC_API_KEY must be set.\n")
        sys.exit(1)

    ok("API keys loaded")

    # ── Check docs ────────────────────────────────────────────────────────────
    if not docs_exist():
        warn(f"No bylaws found (docs/ is empty)")
        print()
        info("Municipal scraping isn't set up yet for AskKamloops (see module docstring).")
        print("  Add PDFs to the docs/ folder manually, then run again.\n")
        sys.exit(0)
    else:
        ok(f"{doc_count()} bylaw PDFs found in docs/")

    # ── Check vector DB ───────────────────────────────────────────────────────
    chunks = get_chunk_count()
    if chunks == 0:
        warn("Vector database is empty - bylaws need to be embedded")
        print()
        answer = input("  Build the database now? (takes 10-20 min) [Y/n]: ").strip().lower()
        if answer in ("", "y", "yes"):
            run_embed(reset=False)
        else:
            print("  Run:  python main.py --setup  when ready.\n")
            sys.exit(0)
    else:
        ok(f"Vector database ready — {chunks:,} chunks indexed")

    # ── Check for provincial law updates ──────────────────────────────────────
    # Municipal update-checking isn't available yet (see run_scraper()) --
    # provincial law updates are fully functional though, since that's a
    # separate BC government API, unaffected by the CivicWeb situation.
    last = get_last_scrape_date()
    print()
    info(f"Municipal bylaws last checked: {last} (manual updates only, for now)")

    answer = input("  Check for provincial law updates before starting? [y/N]: ").strip().lower()
    if answer in ("y", "yes"):
        step("Checking provincial law for updates...")
        provincial_changed = sync_provincial_law()
        if provincial_changed:
            ok(f"{len(provincial_changed)} provincial document(s) updated.")
        else:
            ok("Provincial law is current.")

    # ── Ready — start querying ────────────────────────────────────────────────
    print()
    run_query()


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AskKamloops — City of Kamloops Bylaw Assistant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py              smart startup (recommended)
  python main.py --ask        jump straight to questions
  python main.py --setup      parse + embed everything from docs/ + provincial law
  python main.py --update     check for bylaw updates only
  python main.py --stats      show database info and exit
        """
    )
    parser.add_argument("--ask",    action="store_true", help="Go straight to query mode")
    parser.add_argument("--setup",  action="store_true", help="Run full pipeline from scratch")
    parser.add_argument("--update", action="store_true", help="Check for bylaw updates only")
    parser.add_argument("--stats",  action="store_true", help="Show database stats and exit")
    parser.add_argument("--force",  action="store_true", help="Force re-download all bylaws (use with --setup or --update)")
    parser.add_argument("--backfill", action="store_true", help="Embed any new PDFs in docs/ without wiping existing data")

    args = parser.parse_args()

    if args.stats:
        show_stats()

    elif args.setup:
        header("AskKamloops — Full Setup")
        step("Step 1/2: Checking for municipal bylaw downloads...")
        run_scraper(force=args.force)  # no-ops with a friendly message for now
        step("Step 2/2: Building vector database (docs/ + provincial law)...")
        run_embed(reset=True)
        ok("Setup complete! Run  python main.py --ask  to start querying.")
        print()

    elif args.update:
        header("AskKamloops — Checking for Updates")
        updated = run_scraper(force=args.force)  # no-ops with a friendly message for now
        if updated:
            print()
            warn(f"{len(updated)} bylaw(s) changed — re-embedding updated files...")
            run_embed(reset=False)

        step("Checking provincial law for updates...")
        provincial_changed = sync_provincial_law()

        if updated or provincial_changed:
            ok("Database is up to date.")
        else:
            ok("Provincial law is current. (Municipal update-checking isn't set up yet.)")
        print()

    elif args.backfill:
        header("AskKamloops — Backfill New Documents")
        step("Embedding any new PDFs found in docs/...")
        run_embed(reset=False)
        ok("Backfill complete.")
        print()

    elif args.ask:
        chunks = get_chunk_count()
        if chunks == 0:
            warn("Database is empty. Run:  python main.py --setup  first.\n")
            sys.exit(1)
        run_query()

    else:
        smart_startup()