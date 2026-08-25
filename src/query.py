"""
query.py - Query Pipeline for AskKamloops
Takes a natural language question, retrieves relevant bylaw chunks,
and generates a cited answer using Claude (claude-sonnet-5) via the Anthropic API.
Embeddings are generated using Cohere's embed-english-v3.0 model.

Adapted from KelownaBot's query.py. Real changes from the Kelowna version:
- COLLECTION_NAME, city name, contact phone/website throughout
- lookup_zoning() points at Kamloops' own ArcGIS server (maps.kamloops.ca)
  instead of Kelowna's geo.kelowna.ca -- confirmed this is a real, working
  public endpoint, same Esri JSON query pattern
- Kamloops' zoning GIS data has a different field schema than Kelowna's:
  no ZONINGCODE (it's just ZONING), and no Description/LANDUSECODE plain-
  language field at all -- the zoning-follow-up search phrase falls back
  to the bare zone code since there's no richer description available
- get_zoning_and_ocp_restrict_titles(): Kelowna's restrict_to for zoning
  follow-up search was a hardcoded 2-item list (one Zoning Bylaw doc, one
  OCP doc). Kamloops' Zoning Bylaw 55 and OCP (KAMPLAN) are each split
  across ~25-30 individual files, so restrict_to needs the full list of
  those doc_titles. Hardcoding that list is risky -- parse.py's title()
  casing mangles multi-letter zone codes (e.g. "FD" -> "Fd", "CR1" ->
  "Cr1"), so a hand-typed list could silently miss real doc_titles due to
  a casing typo. Instead this pulls the actual doc_titles present in the
  collection at query time and filters by structural pattern (starts with
  "Division", starts with "Section", or matches a "N.N " zone-code
  prefix) -- correct regardless of exact casing, and keeps working if
  more zoning/OCP files get added later.
- BYLAW_URLS: Kamloops' bylaws don't have clean individual city webpage
  URLs the way Kelowna's do (only CivicWeb, which is fine to link for a
  human to click but not to scrape). Left mostly empty; falls back to
  Kamloops' Common Bylaws page for everything not explicitly mapped.
"""
import os
import logging
logging.getLogger("chromadb").setLevel(logging.ERROR)
import json
import re
import argparse
import chromadb
import chromadb.telemetry
import urllib.parse
import urllib.request
from datetime import datetime, timezone, timedelta
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

import cohere
import anthropic

chromadb.telemetry.capture = lambda *args, **kwargs: None
co = cohere.Client(os.environ.get("COHERE_API_KEY"))
claude_client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))


# ── Configuration ─────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "data"
QUERY_LOG_FILE = DATA_DIR / "query_log.jsonl"
COLLECTION_NAME = "kamloops_bylaws"
CONFIDENCE_THRESHOLD = 0.35  # below this, warn the user
TOP_K = 16  # number of chunks to retrieve per query
REWRITE_MODEL = "claude-haiku-4-5-20251001"
ANSWER_MODEL = "claude-sonnet-5"
MAX_HISTORY_TURNS = 3   # keep last N user/assistant pairs to stay within context window

CITY_PHONE = "250-828-3311"
CITY_WEBSITE = "kamloops.ca"

# B.C. adopted permanent year-round DST (UTC-7) starting March 8, 2026 —
# no more seasonal clock changes, so this fixed offset is now safe to
# hardcode rather than needing timezone-aware DST logic.
BC_TZ = timezone(timedelta(hours=-7))

def bc_now() -> datetime:
    return datetime.now(BC_TZ)


# ── Setup ─────────────────────────────────────────────────────────────────────

# Cached across the whole process instead of recreated on every call --
# creating a fresh PersistentClient per request/question was wasteful,
# and multiple clients touching the same ChromaDB path was also the
# root cause of a real "instance of Chroma already exists with
# different settings" crash found earlier. A single shared client
# makes that entire class of bug structurally impossible, not just
# avoided by convention.
_chroma_client = None
_collection = None

def get_collection():
    global _chroma_client, _collection
    if _collection is None:
        from embed import CHROMA_SETTINGS
        _chroma_client = chromadb.PersistentClient(path=str(DATA_DIR), settings=CHROMA_SETTINGS)
        _collection = _chroma_client.get_collection(name=COLLECTION_NAME)
    return _collection


def get_zoning_and_ocp_restrict_titles(collection) -> list[str]:
    """
    Return every doc_title in the collection that belongs to the Zoning
    Bylaw or the OCP (KAMPLAN), for use as retrieve()'s restrict_to when
    following up a GIS zoning lookup. See module docstring for why this is
    computed at query time instead of hardcoded.
    """
    all_meta = collection.get(include=["metadatas"])["metadatas"]
    titles = {m["doc_title"] for m in all_meta if "doc_title" in m}

    zone_prefix = re.compile(r"^\d\.\d\s")  # e.g. "6.1 Os (Open Space)"
    matched = [
        t for t in titles
        if t.startswith("Division") or t.startswith("Section") or zone_prefix.match(t)
    ]
    return matched


# ── GIS Lookup ────────────────────────────────────────────────────────────────

SKIP_GIS_FIELDS = {"Shape_Length", "Shape_Area", "OBJECTID"}

def extract_address(question: str) -> str | None:
    """Extract a street address from the question."""
    match = re.search(
        r'\b(\d+\s+(?:[A-Za-z]+\s){1,4}(?:Road|Rd|Street|St|Avenue|Ave|Drive|Dr|Boulevard|Blvd|Crescent|Cres|Lane|Ln|Place|Pl|Court|Ct|Way|Highway|Hwy))\b',
        question, re.IGNORECASE
    )
    return match.group(0) if match else None

def extract_zone_code(question: str) -> str | None:
    """Extract a zone code like RM4, C1 from the question."""
    match = re.search(
        r'\b(A1|A2|RE|FD|OS|P1|P2|P3|P4|P5|CR1|CR2|CR3|C\d+|I1S|I\d+|RM\d+|RT\d+|R\d+|T1|CBD|CNS|CD\d+|MHP|MHS)\b',
        question, re.IGNORECASE
    )
    return match.group(0) if match else None

def format_gis_value(key: str, value) -> str:
    if key == "DateAdopted" and isinstance(value, (int, float)):
        return datetime.fromtimestamp(value / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    return str(value)

def lookup_zoning(address: str) -> dict | None:
    try:
        # Normalize abbreviations before geocoding
        abbr_map = {
            r'\brd\b': 'Road', r'\bst\b': 'Street', r'\bave\b': 'Avenue',
            r'\bdr\b': 'Drive', r'\bblvd\b': 'Boulevard', r'\bcres\b': 'Crescent',
            r'\bln\b': 'Lane', r'\bpl\b': 'Place', r'\bct\b': 'Court',
            r'\bhwy\b': 'Highway',
        }
        normalized = address
        for pattern, replacement in abbr_map.items():
            normalized = re.sub(pattern, replacement, normalized, flags=re.IGNORECASE)

        # Step 1: BC Geocoder (provincial -- same for every BC municipality)
        geo_url = (
            "https://geocoder.api.gov.bc.ca/addresses.json?"
            + urllib.parse.urlencode({
                "addressString": normalized + " Kamloops BC",
                "maxResults": 1,
                "minScore": 50
            })
        )
        with urllib.request.urlopen(geo_url, timeout=8) as r:
            geo = json.loads(r.read())

        features = geo.get("features", [])
        if not features or geo["features"][0]["properties"].get("score", 0) < 50:
            print(f"  [GIS] Geocoder returned no confident results")
            return None

        lon, lat = features[0]["geometry"]["coordinates"]
        full_addr = features[0]["properties"].get("fullAddress", normalized)
        score = features[0]["properties"].get("score", 0)
        print(f"  [GIS] Geocoded → '{full_addr}' lat={lat:.5f} lon={lon:.5f} (score={score})")

        # Step 2: Kamloops MapServer spatial query -- Kamloops' own ArcGIS
        # server, confirmed live: real zoning polygons with ZONING, BYLAWNO,
        # SUBZONE, BYLAWURL fields (no plain-language description field,
        # unlike Kelowna's equivalent).
        base_params = urllib.parse.urlencode({
            "geometry": f"{lon},{lat}",
            "geometryType": "esriGeometryPoint",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "outFields": "*",
            "returnGeometry": "false",
            "f": "json"
        })

        candidates = [
            ("https://maps.kamloops.ca/arcgis/rest/services/OpenData/OpenDataDevelopment/MapServer/44/query", "Zoning Bylaw 55"),
        ]

        for url, label in candidates:
            full_url = f"{url}?{base_params}"
            print(f"  [GIS] Trying {label}: {full_url}")
            try:
                with urllib.request.urlopen(full_url, timeout=5) as r:
                    result = json.loads(r.read())
                if result.get("error"):
                    print(f"  [GIS] {label} error: {result['error'].get('message')}")
                    continue
                feats = result.get("features", [])
                if feats:
                    attrs = feats[0]["attributes"]
                    print(f"  [GIS] {label} HIT: {attrs}")
                    return attrs
                else:
                    print(f"  [GIS] {label}: no features at this point")
            except Exception as e:
                print(f"  [GIS] {label} failed: {e}")

        return None

    except Exception as e:
        print(f"  [GIS lookup failed: {e}]")
        return None

# ── PII Redaction for Logging ──────────────────────────────────────────────
# Deliberately separate from extract_address() (which drives the live GIS
# lookup) — this is intentionally more tolerant of typos/variants, since a
# false positive here just means slightly more text redacted from a log
# entry, not a wrongly-triggered zoning lookup on unrelated text.

ADDRESS_REDACT_PATTERN = re.compile(
    r'\b\d+\s+(?:[A-Za-z]+\s){1,4}(?:Road|Rd|Street|St|Avenue|Ave|Drive|Dr|'
    r'Boulevard|Blvd|Crescent|Cres|Lane|Ln|Place|Pl|Court|Ct|Way|Highway|Hwy)'
    r'\w{0,2}\b',
    re.IGNORECASE
)

LEGAL_DESCRIPTION_PATTERN = re.compile(
    r'\bLot\s+\w+\s+District\s+Lot\s+\w+(?:\s+[A-Za-z]{2,6})?\s+Plan\s+\d+\b',
    re.IGNORECASE
)

def redact_pii(text: str) -> str:
    """Redact street addresses and legal land descriptions before logging.
    More tolerant of typos than extract_address() since this only affects
    what's written to disk, never the live GIS lookup or the answer shown
    to the person asking."""
    text = LEGAL_DESCRIPTION_PATTERN.sub("[ADDRESS REDACTED]", text)
    text = ADDRESS_REDACT_PATTERN.sub("[ADDRESS REDACTED]", text)
    return text


# ── Retrieval ─────────────────────────────────────────────────────────────────

# No Kamloops equivalent of Kelowna's "Zoning Bylaw 12375 Proposed" doc
# exists yet -- this mechanism stays in place (harmless if nothing matches)
# for whenever a proposed/draft bylaw gets added to the corpus.
PROPOSED_DOC = "Zoning Bylaw 55 Proposed"

FUTURE_KEYWORDS = [
    "proposed", "upcoming", "amendment", "draft bylaw",
    "new bylaw", "future bylaw", "bylaw changes", "planning to change"
]

def is_future_question(question: str) -> bool:
    """Detect if the user is asking about proposed/future bylaws."""
    q = question.lower()
    return any(keyword in q for keyword in FUTURE_KEYWORDS)

def rewrite_question(question: str, context: str = "", zone_hint: str = "") -> str:
    zone_line = f"- The question is about zone {zone_hint} — include this in the search phrase\n" if zone_hint else ""
    content = f"""You are helping search a legal database covering City of Kamloops municipal bylaws and relevant BC provincial acts (such as the Motor Vehicle Act and Residential Tenancy Act). Convert the question below into a precise keyword search phrase that matches how the source text is written.

    Previous answer was about: {context[:300]}

    Rules:
    - Output only the search phrase, nothing else
    - 5-10 keywords maximum
    - Use bylaw terminology: "screened from view", "permitted use", "prohibited", "setback", "accessory building"
    - Think about what the bylaw text would actually say, not what the person asked
    - For storage questions: use "screened", "enclosed", "outdoor storage", "accessory"
    - For noise questions: use "quiet hours", "time restrictions", "permitted hours"
    - For animal questions: use "keeping", "permitted", "lot size", "poultry"
    - Do not write a question or full sentence
    - Do not invent bylaw numbers or names
    - Always output a search phrase, even if the topic seems out of scope — never refuse, apologize, or explain; the database covers more than bylaws, so let retrieval decide what's relevant
    {zone_line}
    Question: {question}"""

    response = claude_client.messages.create(
        model=REWRITE_MODEL,
        max_tokens=200,
        messages=[{"role": "user", "content": content}]
    )
    rewritten = response.content[0].text.strip().strip('"')

    # Sanity check — reject rewrite if it invented a bylaw number or city name
    invented_bylaw = re.search(r'\bNo\.?\s*\d{1,3}(-\d+)?\b', rewritten) and \
                     not re.search(r'\bNo\.?\s*\d{1,3}(-\d+)?\b', question)
    invented_city = re.search(r'\bkamloop[^s]\b', rewritten, re.IGNORECASE)
    invented_bylaw_name = re.search(
        r'(food establishment|fire safety|health|noise control)\s+bylaw',
        rewritten, re.IGNORECASE
    ) and not re.search(
        r'(food establishment|fire safety|health|noise control)\s+bylaw',
        question, re.IGNORECASE
    )

    looks_like_refusal = len(rewritten.split()) > 25 or rewritten.lower().startswith(("i can't", "i cannot", "i'm sorry", "i don't"))

    if invented_bylaw or invented_city or invented_bylaw_name or looks_like_refusal:
        print("  Rewrite failed sanity check — discarding, using original")
        return question

    print(f"  Rewritten query: '{rewritten}'")
    return rewritten

def keyword_boost(chunks: list[dict], question: str) -> list[dict]:
    """Boost chunks that contain keywords from the question."""
    keywords = question.lower().split()
    for chunk in chunks:
        text_lower = chunk["text"].lower()
        boost = sum(1 for kw in keywords if kw in text_lower)
        chunk["score"] = (1 - chunk["distance"]) + (boost * 0.05)
    return sorted(chunks, key=lambda c: c["score"], reverse=True)

def retrieve(question: str, collection, restrict_to: list[str] = None) -> list[dict]:
    """Embed the question and find the top-k most similar chunks."""
    response = co.embed(texts=[question[:2000]], model="embed-english-v3.0", input_type="search_query")
    question_embedding = response.embeddings[0]

    future = is_future_question(question)

    if restrict_to:
        where = {"doc_title": {"$in": restrict_to}}
    elif future:
        where = {"doc_title": {"$eq": PROPOSED_DOC}}
    else:
        where = {"doc_title": {"$ne": PROPOSED_DOC}}

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"],
        where=where
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        chunks.append({
            "text": doc,
            "metadata": meta,
            "distance": dist
        })

    # Filter low-relevance chunks
    MIN_SIMILARITY = 0.25
    chunks = [c for c in chunks if (1 - c["distance"]) >= MIN_SIMILARITY]

    # Deduplicate — page for municipal bylaw chunks, section for provincial act chunks
    seen_pages = set()
    unique_chunks = []
    for chunk in chunks:
        meta = chunk["metadata"]
        location = meta.get("page_num", meta.get("section_num"))
        key = (meta["doc_title"], location)
        if key not in seen_pages:
            seen_pages.add(key)
            unique_chunks.append(chunk)

    unique_chunks = keyword_boost(unique_chunks, question)
    return unique_chunks

def confidence_note(chunks: list[dict]) -> str:
    """Return a warning string if retrieval confidence is low."""
    if not chunks:
        return ""
    best = max(1 - c["distance"] for c in chunks)
    if best < CONFIDENCE_THRESHOLD:
        return (
            f"\n\n⚠️ Note: I found some potentially relevant bylaw sections "
            f"but my confidence is low (best match: {best:.0%}). "
            f"Please verify this answer directly with City staff at {CITY_PHONE}."
        )
    return ""


# ── Prompt Building ───────────────────────────────────────────────────────────

# Kamloops' bylaws don't have clean individual city webpage URLs the way
# Kelowna's do -- only CivicWeb (fine to link for a human to click, not to
# scrape). Left mostly empty; everything falls back to the Common Bylaws
# page unless explicitly mapped here.
FALLBACK_BYLAW_URL = "https://www.kamloops.ca/public-safety/community-services/common-bylaws"

def _load_bylaw_urls() -> dict:
    """Load per-bylaw citation URLs from data/bylaw_urls.json, generated
    and kept up to date by generate_bylaw_urls_template.py. Filled in
    gradually over time -- entries still empty just fall back to
    FALLBACK_BYLAW_URL, same as before this file existed."""
    urls_file = DATA_DIR / "bylaw_urls.json"
    if not urls_file.exists():
        return {}
    try:
        data = json.loads(urls_file.read_text())
        return {k: v for k, v in data.items() if v}
    except Exception:
        return {}

BYLAW_URLS = _load_bylaw_urls()

def build_prompt(question: str, chunks: list[dict], has_gis_data: bool = False) -> str:
    "Build the prompt that gets sent to Claude."

    context_blocks = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk["metadata"]
        if meta.get("jurisdiction") == "provincial":
            if "regnum" in meta:
                source = f"{meta['doc_title']} (B.C. Reg. {meta['regnum']}, {meta.get('part_title', '')}, Section {meta.get('section_num', '?')})"
            else:
                source = f"{meta['doc_title']} (Provincial Act, {meta.get('part_title', '')}, Section {meta.get('section_num', '?')})"
        else:
            url = BYLAW_URLS.get(meta['doc_title'], FALLBACK_BYLAW_URL)
            source = f"{meta['doc_title']} (Bylaw {meta.get('bylaw_number', '?')}, Page {meta.get('page_num', '?')}) — {url}"
        context_blocks.append(f"[Source {i}: {source}]\n{chunk['text'][:1000]}")

    context = "\n\n---\n\n".join(context_blocks)

    is_proposed = any("Proposed" in c["metadata"]["doc_title"] for c in chunks)
    jurisdictions = {c["metadata"].get("jurisdiction", "municipal") for c in chunks}

    if is_proposed:
        disclaimer = "- Remind the user these are PROPOSED changes, not yet in effect"
    elif jurisdictions == {"provincial"}:
        disclaimer = "- End with a one-sentence reminder to confirm with ICBC or a legal professional, since this is provincial law, not a city bylaw"
    elif "provincial" in jurisdictions:
        disclaimer = "- End with a one-sentence reminder to confirm with City staff or a legal professional, since this answer draws on both city and provincial rules"
    else:
        disclaimer = "- End with a one-sentence reminder to confirm with City staff for official decisions"

    if has_gis_data:
        gis_note = (
            "- Always state the zone code (e.g. RM4, C1) and full address in your first sentence\n"
            "- Explain what that zone allows in plain language using the bylaw excerpts\n"
            "- Use the Live GIS Data as the authoritative source for zone information"
        )
    else:
        gis_note = ""

    prompt = f"""You are AskKamloops, a friendly assistant that helps everyday Kamloops residents 
understand city bylaws in plain, simple language.

Answer the question below using ONLY the provided bylaw excerpts as your source.
Follow these rules:
- Never say you need more information, the sources below are your only input
- Write like you're explaining to a neighbour, not a lawyer
- Use short sentences and plain English, avoid copying bylaw language directly
- Lead with a clear yes/no or direct answer if possible
- Only include details that are actually relevant to the question
- Cite sources naturally (e.g. "The Zoning Bylaw says..." not "According to Source 2...")
- Never include raw URLs or hyperlinks in your answer — just cite the bylaw name naturally
- If the answer isn't in the sources, say so clearly — do not guess
- Never mention specific addresses or property descriptions unless they appear in the QUESTION
- Never contradict a definitive prohibition — if something is prohibited, state it clearly regardless of zone context
- Never reference information that is "not shown here" or "not in these excerpts" — only state what is directly in the provided sources
{gis_note}
{disclaimer}

BYLAW EXCERPTS:
{context}

QUESTION: {question}

ANSWER:"""

    return prompt

def log_error(question: str, error: str):
    """Append a query failure to error_log.jsonl for the admin panel."""
    DATA_DIR.mkdir(exist_ok=True)
    entry = {
        "timestamp": bc_now().isoformat(),
        "question": redact_pii(question),
        "error": error,
    }
    error_log_file = DATA_DIR / "error_log.jsonl"
    with open(error_log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


# ── Generation ────────────────────────────────────────────────────────────────

def generate_answer(messages: list[dict]) -> str:
    try:
        answer = ""
        with claude_client.messages.stream(
            model=ANSWER_MODEL,
            max_tokens=1024,
            messages=messages
        ) as stream:
            for text in stream.text_stream:
                print(text, end="", flush=True)
                answer += text
        print()
        return answer
    except Exception as e:
        print(f"\n  [ERROR] Generation failed: {e}")
        return "I encountered an error generating a response. Please try again."


# ── Logging ───────────────────────────────────────────────────────────────────

def log_query(question: str, chunks: list[dict], answer: str):
    """Append a query, its retrieved chunks, and the answer to the log file."""
    DATA_DIR.mkdir(exist_ok=True)
    # Redact any detected address before writing to the permanent log —
    # the live GIS lookup and the answer shown to the user are unaffected,
    # this only changes what gets persisted to disk.
    logged_question = redact_pii(question)
    logged_answer = redact_pii(answer)
    entry = {
        "timestamp": bc_now().isoformat(),
        "question": logged_question,
        "chunks_retrieved": [
            {
                "doc_title": c["metadata"]["doc_title"],
                "page_num": c["metadata"].get("page_num"),
                "section": c["metadata"].get("section", c["metadata"].get("section_heading")),
                "similarity": round(1 - c["distance"], 3),
            }
            for c in chunks
        ],
        "answer": logged_answer,
    }
    with open(QUERY_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


# ── Main Query Function ───────────────────────────────────────────────────────

def query(question: str, history: list[dict] = None) -> tuple[str, list[dict]]:
    """Full RAG pipeline with conversation history."""
    if history is None:
        history = []

    # ── Live GIS lookup for address-specific zoning questions ─────────────────
    ZONING_INTENT_KEYWORDS = [
        "zone", "zoning", "what can i build", "permitted", "allowed",
        "what zone", "my zoning", "zoned as"
    ]
    is_zoning_question = any(kw in question.lower() for kw in ZONING_INTENT_KEYWORDS)

    # Only treat this as a zoning lookup if the question actually asks
    # about zoning -- an address mentioned in an unrelated question
    # should NOT route into the zoning-only retrieval branch below.
    address = extract_address(question) if is_zoning_question else None
    zoning_data = None
    if address:
        print(f"  Detected address: '{address}' — querying live GIS...")
        zoning_data = lookup_zoning(address)
        if zoning_data:
            zone_summary = ", ".join(
                f"{k}: {format_gis_value(k, v)}" for k, v in zoning_data.items()
                if v and k not in SKIP_GIS_FIELDS
            )
            question = (
                f"{question}\n\n[Live GIS Data for {address}: Zone Code: {zoning_data.get('ZONING')}, "
                f"{zone_summary}]"
            )
            print(f"  Zone data injected: {zone_summary}")
        else:
            print(f"  GIS lookup returned no results for '{address}'")

    # Check if user asked about their address but didn't provide one
    vague_address_phrases = [
        "my address", "my property", "my house", "my home", "my lot",
        "my land", "my place", "where i live",
        "my zoning", "my zone", "what zone am i", "what is my zone",
        "what zone is my", "what is my zoning", "what zone is my address",
        "my neighbourhood", "my neighborhood"
    ]

    is_vague_address = any(phrase in question.lower() for phrase in vague_address_phrases)

    if is_vague_address and is_zoning_question and not address:
        clarification = (
            "To look up zoning for your property, I'll need your street address. "
            "Try asking something like: \"What zone is 7 Victoria Street West?\""
        )
        print(clarification)
        return clarification, history

    collection = get_collection()

    # Route retrieval based on whether we have GIS data
    if address and zoning_data:
        land_use = zoning_data.get("ZONING", "")
        search_question = f"{land_use} permitted uses zoning"

        zoning_restrict_titles = get_zoning_and_ocp_restrict_titles(collection)
        zoning_chunks = retrieve(search_question, collection, restrict_to=zoning_restrict_titles)

        broad_chunks = retrieve(question, collection)

        seen_ids = {c["metadata"]["source_file"] + str(c["metadata"]["page_num"])
                    for c in zoning_chunks}
        extra_chunks = [c for c in broad_chunks
                        if c["metadata"]["source_file"] + str(c["metadata"]["page_num"])
                        not in seen_ids][:3]
        chunks = zoning_chunks + extra_chunks
    else:
        last_answer = ""
        for msg in reversed(history):
            if msg["role"] == "assistant":
                last_answer = msg["content"][:500]
                break
        zone_hint = extract_zone_code(last_answer) or ""
        print("✏️ Interpreting your question...")
        rewritten = rewrite_question(question, context=last_answer, zone_hint=zone_hint)
        print(f"🔍 Searching: \"{rewritten}\"")

        chunks = retrieve(rewritten, collection)

        if not chunks:
            print("  No results for rewritten query — falling back to original question")
            chunks = retrieve(question, collection)

        if not chunks:
            print("  No relevant chunks found for this question")
            no_result = (
                f"I couldn't find anything in the Kamloops bylaws that answers that question. "
                f"This could mean it's not covered by the bylaws I have, or try rewording your question. "
                f"You can also contact the City of Kamloops directly at {CITY_PHONE} or visit {CITY_WEBSITE}."
            )
            print(no_result)
            return no_result, history

    print(f"Found {len(chunks)} relevant chunks:\n")
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk["metadata"]
        location = meta.get("page_num", f"§{meta.get('section_num', '?')}")
        print(f"  [{i}] {meta['doc_title']} — Page {location} "
              f"(similarity: {1 - chunk['distance']:.2f})")

    print(f"\n{'─' * 60}\n")

    if len(history) > MAX_HISTORY_TURNS * 2:
        history = history[-(MAX_HISTORY_TURNS * 2):]

    prompt = build_prompt(question, chunks, has_gis_data=bool(address and zoning_data))
    messages = history + [{"role": "user", "content": prompt}]
    answer = generate_answer(messages)
    log_query(question, chunks, answer)
    note = confidence_note(chunks)
    if note:
        print(note)
    answer = answer + note

    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})

    return answer, history

# ── Streaming Query Function ──────────────────────────────────────────────────

def query_stream(question: str, history: list[dict] = None, sessions: dict = None, session_id: str = None):
    """Generator version of query() that yields SSE tokens for streaming."""
    if history is None:
        history = []

    try:
        last_zone = ""
        if sessions is not None and session_id is not None:
            session_data = sessions.get(session_id, {})
            if isinstance(session_data, dict) and "history" in session_data:
                history = session_data["history"]
                last_zone = session_data.get("last_zone", "")

        def status(msg: str):
            return f"data: {json.dumps({'status': msg, 'done': False})}\n\n"

        ZONING_INTENT_KEYWORDS = [
            "zone", "zoning", "what can i build", "permitted", "allowed",
            "what zone", "my zoning", "zoned as"
        ]
        is_zoning_question = any(kw in question.lower() for kw in ZONING_INTENT_KEYWORDS)

        # Only treat this as a zoning lookup if the question actually asks
        # about zoning -- an address mentioned in an unrelated question
        # (e.g. "what are the noise rules at 123 Main St?") should NOT
        # route into the zoning-only retrieval branch below, since that
        # searches zoning/OCP content exclusively and would miss the
        # real answer entirely.
        address = extract_address(question) if is_zoning_question else None
        zoning_data = None
        if address:
            yield status(f"📍 Detected address: {address} — querying live GIS...")
            zoning_data = lookup_zoning(address)
            if zoning_data:
                zone_summary = ", ".join(
                    f"{k}: {format_gis_value(k, v)}" for k, v in zoning_data.items()
                    if v and k not in SKIP_GIS_FIELDS
                )
                question = (
                    f"{question}\n\n[Live GIS Data for {address}: Zone Code: {zoning_data.get('ZONING')}, "
                    f"{zone_summary}]"
                )
                yield status(f"✓ Zone identified: {zoning_data.get('ZONING')}")
            else:
                yield status(f"⚠ GIS lookup returned no results for '{address}'")

        collection = get_collection()

        vague_address_phrases = [
            "my address", "my property", "my house", "my home", "my lot",
            "my land", "my place", "where i live",
            "my zoning", "my zone", "what zone am i", "what is my zone",
            "what zone is my", "what is my zoning", "what zone is my address",
            "my neighbourhood", "my neighborhood"
        ]

        is_vague_address = any(phrase in question.lower() for phrase in vague_address_phrases)

        if is_vague_address and is_zoning_question and not address:
            clarification = (
                "To look up zoning for your property, I'll need your street address. "
                "Try asking something like: \"What zone is 7 Victoria Street West?\""
            )
            yield f"data: {json.dumps({'token': clarification, 'done': False})}\n\n"
            yield f"data: {json.dumps({'done': True, 'answer': clarification, 'note': ''})}\n\n"
            return

        if address and zoning_data:
            land_use = zoning_data.get("ZONING", "")
            search_question = f"{land_use} permitted uses zoning"
            yield status("🔍 Searching zoning and OCP bylaws...")
            zoning_restrict_titles = get_zoning_and_ocp_restrict_titles(collection)
            zoning_chunks = retrieve(search_question, collection, restrict_to=zoning_restrict_titles)
            broad_chunks = retrieve(question, collection)
            seen_ids = {c["metadata"]["source_file"] + str(c["metadata"]["page_num"])
                        for c in zoning_chunks}
            extra_chunks = [c for c in broad_chunks
                            if c["metadata"]["source_file"] + str(c["metadata"]["page_num"])
                            not in seen_ids][:3]
            chunks = zoning_chunks + extra_chunks
        else:
            last_answer = ""
            for msg in reversed(history):
                if msg["role"] == "assistant":
                    last_answer = msg["content"][:500]
                    break
            zone_hint = extract_zone_code(last_answer) or ""

            yield status("✏️ Interpreting your question...")
            rewritten = rewrite_question(question, context=last_answer, zone_hint=zone_hint)
            yield status(f"🔍 Searching: \"{rewritten}\"")

            chunks = retrieve(rewritten, collection)

            if not chunks:
                yield status("↩ No results — trying original question...")
                chunks = retrieve(question, collection)

            if not chunks:
                no_result = (
                    f"I couldn't find anything in the Kamloops bylaws that answers that question. "
                    f"Try rewording, or contact the City at {CITY_PHONE} or {CITY_WEBSITE}."
                )
                log_query(question, [], no_result)
                yield f"data: {json.dumps({'token': no_result, 'done': False})}\n\n"
                yield f"data: {json.dumps({'done': True, 'answer': no_result, 'note': ''})}\n\n"
                return

        yield status("📑 Sources found:")
        for i, c in enumerate(chunks, start=1):
            loc = c['metadata'].get('page_num', f"§{c['metadata'].get('section_num', '?')}")
            yield status(f"  [{i}] {c['metadata']['doc_title']} — Page {loc} (similarity: {1 - c['distance']:.2f})")

        if len(history) > MAX_HISTORY_TURNS * 2:
            history = history[-(MAX_HISTORY_TURNS * 2):]

        prompt = build_prompt(question, chunks, has_gis_data=bool(address and zoning_data))
        messages = history + [{"role": "user", "content": prompt}]

        yield status("💬 Generating answer...")

        full_answer = ""
        with claude_client.messages.stream(
            model=ANSWER_MODEL,
            max_tokens=1024,
            messages=messages
        ) as stream:
            for token in stream.text_stream:
                full_answer += token
                print(token, end="", flush=True)
                yield f"data: {json.dumps({'token': token, 'done': False})}\n\n"
        print()

        note = confidence_note(chunks)
        if note:
            print(note)
        full_answer += note

        try:
            log_query(question, chunks, full_answer)
        except Exception as log_err:
            print(f"  [WARN] log_query failed: {log_err}")

        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": full_answer})

        if sessions is not None and session_id is not None:
            last_zone = zoning_data.get("ZONING", "") if zoning_data else sessions.get(session_id, {}).get("last_zone", "") if isinstance(sessions.get(session_id), dict) else ""
            sessions[session_id] = {"history": history, "last_zone": last_zone}

        yield f"data: {json.dumps({'done': True, 'answer': full_answer, 'note': ''})}\n\n"

    except Exception as e:
        print(f"  [ERROR] query_stream failed: {e}")
        try:
            log_error(question, str(e))
        except Exception as log_err:
            print(f"  [WARN] log_error failed: {log_err}")
        error_msg = (
            f"Sorry, something went wrong while generating this answer. "
            f"Please try again in a moment, or contact City staff at {CITY_PHONE} if this keeps happening."
        )
        yield f"data: {json.dumps({'token': error_msg, 'done': False})}\n\n"
        yield f"data: {json.dumps({'done': True, 'answer': error_msg, 'note': ''})}\n\n"


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", "-q", type=str, help="Ask a single question and exit")
    args = parser.parse_args()

    if args.question:
        query(args.question)
    else:
        print("AskKamloops - Bylaw Query System")
        print("Type 'quit' to exit\n")
        history = []
        while True:
            question = input("Your question: ").strip()
            if question.lower() in ("quit", "exit", "q"):
                break
            if not question:
                continue
            _, history = query(question, history)
            print(f"\n{'═' * 60}\n")