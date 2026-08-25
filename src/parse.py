"""
parse.py - PDF Parser & Chunker for AskKamloops
Extracts text from bylaw PDFs and splits into chunks
with metadata preserved for accurate citations.

Adapted from KelownaBot's parse.py. The only structural change is
extract_pages(): text extraction now goes through poppler's pdftotext
(subprocess) instead of PyMuPDF's page.get_text("text"). PyMuPDF's
word-reconstruction heuristic was inserting spurious spaces after
ligature glyphs (fi/ff/ffi) in KAMPLAN's font -- e.g. "affordable"
came out as "aff ordable", "Official" as "Offi cial". pdftotext's
default (reading-order) mode extracts these correctly, and also
happens to put each defined term / header on its own line, which
lines up with looks_like_section()'s line-based regex just as well
as PyMuPDF did -- so nothing downstream of extract_pages() needed
to change.
"""

from datetime import datetime
import subprocess
import re
from pathlib import Path


# ── Configuration ────────────────────────────────────────────────────────────

DOCS_DIR = Path(__file__).parent.parent / "docs"
CHUNK_SIZE = 500        # target words per chunk
CHUNK_OVERLAP = 150     # words of overlap between chunks

PDFTOTEXT_BIN = "pdftotext"   # assumes poppler-utils is installed and on PATH


# ── Helpers ──────────────────────────────────────────────────────────────────

def extract_bylaw_number(filename: str) -> str:
    """Pull bylaw number from filename e.g. zoning_bylaw_12375 -> 12375"""
    match = re.search(r"(\d{4,5})", filename)
    return match.group(1) if match else "unknown"


NUMBER_WORDS = r"(?:ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN|ELEVEN|TWELVE|THIRTEEN|FOURTEEN|FIFTEEN|SIXTEEN|SEVENTEEN|EIGHTEEN|NINETEEN|TWENTY)"

def looks_like_section(line: str) -> bool:
    line = line.strip()
    if re.match(r"^\d+(\.\d+)+", line):
        return True
    if re.match(rf"^(PART|SECTION|DIVISION)\s+(\d+|{NUMBER_WORDS})\b", line, re.IGNORECASE):
        return True
    if re.match(r"^(Schedule|Appendix)\s+[A-Z]", line, re.IGNORECASE):
        return True
    # Zone codes like "RU1 —" or "UC2 —"
    if re.match(r"^[A-Z]{1,2}\d{1,2}[A-Z]?\s*[–\-—]", line):
        return True
    # ALL CAPS section titles — require at least 2 words to avoid false matches
    if re.match(r"^[A-Z][A-Z\s]{4,40}$", line) and len(line.split()) >= 2:
        return True
    # "Section 3 – Enforcement" style (with unicode en-dash)
    if re.match(r"^Section\s+\d+\s*[–\-—]", line, re.IGNORECASE):
        return True
    return False


# Repeating navigation bars / boilerplate that appear on every page.
# Kept from KelownaBot's list; Kamloops-specific patterns (e.g. the
# Legislative Services consolidation disclaimer) get added here as
# we spot them during testing.
NAV_PATTERNS = [
    r"Definitions\s*/\s*General Rules\s*/\s*Site Layout.*",
    r"Agriculture\s*&\s*Rural Zones\s*Suburban Residential Zones.*",
    r"Uses\s*A1 Regs\s*Regs\s*Uses.*",
    r"For more information,\s*visit[\s\S]*?kelowna\.ca",
    r"Page\s+\w+\s*Zoning Bylaw No\.\s*\d+",
    r"[.]{4,}",
    r"Kelowna\.ca/\S+",
    r"(?s)This bylaw is placed on the Internet for convenience only.*?electronic version\.",
    # Kamloops consolidation disclaimer, seen on Traffic Bylaw No. 23-30
    r"This is a consolidated bylaw prepared by the City of Kamloops for information only\..*?legislate@kamloops\.ca\.",
    # "CITY OF KAMLOOPS" letterhead on every consolidated bylaw's title page --
    # matches looks_like_section()'s ALL-CAPS pattern, so without this it gets
    # picked up as a bogus "Section: CITY OF KAMLOOPS" on every single bylaw's
    # first chunk. Anchored to a standalone line so it never strips the phrase
    # if it legitimately appears mid-sentence in real body text.
    r"^CITY OF KAMLOOPS$",
]

def strip_nav_boilerplate(text: str) -> str:
    """Remove repeating navigation bars and page headers from bylaw PDFs."""
    for pattern in NAV_PATTERNS:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE | re.MULTILINE)
    return text.strip()


def clean_text(text: str) -> str:
    # Collapse spaces/tabs but NOT newlines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"[^\x20-\x7E\n\u2013\u2014\u2012]", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ── Core Extraction ──────────────────────────────────────────────────────────

def is_toc_page(text: str) -> bool:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines:
        return False

    # Path 1: Real TOC entries look like "1.7 Land Dedications ....... 6"
    # Detect the dot-leader pattern directly instead of just counting short lines,
    # since setback/regulation tables also have lots of short lines but no dot leaders.
    dot_leader_lines = sum(1 for l in lines if re.search(r"[.]{4,}\s*\d+\s*$", l))
    if dot_leader_lines / len(lines) > 0.3:
        return True

    # Path 2: Bare-list index/TOC pages with no dot leaders or page numbers --
    # just a column of numbers (e.g. "301") followed by a column of ALL-CAPS
    # labels (e.g. "TRAFFIC CONTROL DEVICES"), which is what Kamloops' Traffic
    # Bylaw INDEX page collapses into once pdftotext linearizes the two-column
    # layout. Real bylaw body text is always mostly lowercase prose ("No person
    # shall..."); an index/label listing is almost entirely bare numbers and
    # capitalized labels. That contrast is a much more reliable signal here
    # than trying to match this specific column-splitting artifact.
    if len(lines) >= 8:
        letters = [c for c in text if c.isalpha()]
        lowercase_fraction = (sum(1 for c in letters if c.islower()) / len(letters)) if letters else 0
        bare_list_lines = sum(
            1 for l in lines
            if re.match(r"^\d{1,4}$", l) or re.match(r"^[A-Z][A-Z\s]{2,40}$", l)
        )
        bare_list_fraction = bare_list_lines / len(lines)
        if lowercase_fraction < 0.15 and bare_list_fraction > 0.5:
            return True

    return False


def _run_pdftotext(pdf_path: Path) -> str:
    """
    Run poppler's pdftotext on the whole PDF, default (reading-order) mode.
    Returns raw stdout -- pages are separated by form-feed (\\x0c) characters.
    """
    result = subprocess.run(
        [PDFTOTEXT_BIN, str(pdf_path), "-"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return result.stdout


def detect_running_headers(raw_pages: list[str], min_page_count: int = 2, min_page_fraction: float = 0.2) -> set[str]:
    """
    Find lines that repeat across many pages of the same PDF -- the
    signature of a running header/footer (e.g. KAMPLAN's per-chapter
    footer "LAND USE POLICIES" repeated on every Section D page).

    These get misidentified as real section headers by looks_like_section()
    because they're short ALL-CAPS lines, same as a genuine header --
    but a genuine header appears once, a running header/footer repeats
    on most pages of the document. That repetition is what we detect
    here, rather than hardcoding specific wording per KAMPLAN chapter.

    A line qualifies as a running header if it appears on at least
    min_page_count pages AND at least min_page_fraction of all pages
    -- both thresholds guard against short documents (e.g. a 2-page
    PDF) where a genuine section header might legitimately repeat once
    or twice (e.g. re-stated at the top of a continued sub-section).
    """
    if len(raw_pages) < min_page_count:
        return set()  # too short a document for repetition to be meaningful

    from collections import Counter
    line_page_counts = Counter()

    for raw_text in raw_pages:
        text = clean_text(raw_text)
        # Only look at candidate lines -- same shape looks_like_section()
        # would treat as an ALL-CAPS header -- since that's the failure
        # mode we're guarding against. No need to touch numbered/PART
        # style headers; those aren't the ones getting false-triggered.
        seen_on_this_page = set()
        for line in text.splitlines():
            stripped = line.strip()
            if re.match(r"^[A-Z][A-Z\s]{4,40}$", stripped) and len(stripped.split()) >= 2:
                seen_on_this_page.add(stripped)
        for line in seen_on_this_page:
            line_page_counts[line] += 1

    threshold = max(min_page_count, int(len(raw_pages) * min_page_fraction))
    return {line for line, count in line_page_counts.items() if count >= threshold}


def extract_pages(pdf_path: Path) -> list[dict]:
    """
    Extract text from each page of a PDF via pdftotext.
    Returns list of {page_num, text, section} dicts.
    """
    raw = _run_pdftotext(pdf_path)
    raw_pages = raw.split("\x0c")
    # pdftotext emits a trailing form feed, which leaves a trailing empty
    # "page" after the split -- drop it so page_num stays aligned with
    # the PDF's actual page count.
    if raw_pages and raw_pages[-1].strip() == "":
        raw_pages = raw_pages[:-1]

    running_headers = detect_running_headers(raw_pages)
    if running_headers:
        print(f"  Detected running header(s)/footer(s), stripping: {sorted(running_headers)}")

    pages = []
    current_section = "preamble"

    for page_num, raw_text in enumerate(raw_pages, start=1):
        text = clean_text(raw_text)
        if is_toc_page(text):
            print(f"  Skipping TOC page {page_num}")
            continue
        text = strip_nav_boilerplate(text)  # remove repeating nav bars before chunking

        # Strip detected running headers/footers -- same idea as
        # strip_nav_boilerplate() above, but for patterns we found by
        # scanning this specific document rather than a hardcoded list.
        if running_headers:
            text = "\n".join(
                line for line in text.splitlines()
                if line.strip() not in running_headers
            )

        if not text:
            continue

        # Track the last section header seen on this page
        for line in text.splitlines():
            if looks_like_section(line):
                current_section = line.strip()

        pages.append({
            "page_num": page_num,
            "text": text,
            "section": current_section,
        })

    return pages


# ── Section Splitting ─────────────────────────────────────────────────────────

def extract_header_label(line: str, max_header_words: int = 8) -> tuple[str, str]:
    """
    Given a line that looks_like_section() matched, split it into a short
    header label and any leftover body text that shouldn't be swallowed
    into the label.

    Numbered clauses (e.g. "13.43") sometimes start a full sentence on the
    same line as their number -- looks_like_section() correctly identifies
    these as new sections, but naively using the whole line as the header
    produces citations like "13.43 Where required, additional inspections
    may be required in the following cases:" instead of just "13.43". Only
    truncate for the numbered-clause pattern -- ALL CAPS / PART / Schedule
    headers are genuinely short titles already and should stay intact.
    """
    if re.match(r"^\d+(\.\d+)+", line):
        words = line.split()
        if len(words) > max_header_words:
            number = re.match(r"^(\d+(\.\d+)+)", line).group(1)
            rest = line[len(number):].strip()
            return number, rest
    return line, ""


def split_into_sections(pages: list[dict]) -> list[dict]:
    """Group pages into logical sections based on header detection."""
    sections = []
    current_section_lines = []
    current_header = "preamble"
    current_page = pages[0]["page_num"] if pages else 1

    for page in pages:
        for line in page["text"].splitlines():
            if looks_like_section(line.strip()):
                # Always emit, even with empty text — consecutive short
                # headers (e.g. a numbered list like "1.2. Cedar Creek Park")
                # would otherwise be silently dropped here before
                # chunk_sections() ever gets a chance to merge them forward.
                sections.append({
                    "header": current_header,
                    "text": " ".join(current_section_lines),
                    "page_num": current_page,
                })
                header_label, leftover = extract_header_label(line.strip())
                current_header = header_label
                current_section_lines = [leftover] if leftover else []
                current_page = page["page_num"]
            else:
                if line.strip():
                    current_section_lines.append(line.strip())

    # Emit the last section
    sections.append({
        "header": current_header,
        "text": " ".join(current_section_lines),
        "page_num": current_page,
    })

    return sections


# ── Chunking ─────────────────────────────────────────────────────────────────

def split_sentences(text: str) -> list[str]:
    """Split text into sentences using punctuation boundaries."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip()]


def chunk_sections(sections: list[dict], filename: str) -> list[dict]:
    """Turn sections into sentence-aware chunks with overlap."""
    bylaw_number = extract_bylaw_number(filename)
    doc_title = filename.replace("_", " ").replace(".pdf", "").title()
    downloaded_date = datetime.now().strftime("%Y-%m-%d")

    chunks = []
    chunk_index = 0

    # Merge undersized "sections" forward into the next real one instead of
    # discarding them. looks_like_section() over-triggers on numbered list
    # items (e.g. "1.2. Cedar Creek Park" inside a schedule), which used to
    # get silently dropped by the <15-word filter below — this preserves
    # that content by attaching it to whatever section comes next.
    merged_sections = []
    carry_over = ""
    for section in sections:
        combined = (section["header"] + " " + section["text"]).strip()
        words = combined.split()
        if not words:
            continue

        avg_word_len = sum(len(w) for w in words) / len(words)
        if avg_word_len > 20:
            continue  # still genuine garbage — not carried forward

        if len(words) < 15:
            carry_over += " " + combined
            continue

        if carry_over:
            section = dict(section)
            section["text"] = carry_over.strip() + " " + section["text"]
            carry_over = ""
        merged_sections.append(section)

    if carry_over:
        if merged_sections:
            merged_sections[-1] = dict(merged_sections[-1])
            merged_sections[-1]["text"] += " " + carry_over.strip()
        else:
            merged_sections.append({
                "header": "misc",
                "text": carry_over.strip(),
                "page_num": sections[0]["page_num"] if sections else 1
            })

    for section in merged_sections:
        sentences = split_sentences(section["text"])

        if not sentences:
            continue

        buffer_sentences = []
        buffer_word_count = 0

        for sentence in sentences:
            sentence_words = len(sentence.split())
            buffer_sentences.append(sentence)
            buffer_word_count += sentence_words

            if buffer_word_count >= CHUNK_SIZE:
                chunk_text = f"{section['header']} — " + " ".join(buffer_sentences)
                chunks.append({
                    "id": f"{filename}__chunk_{chunk_index}",
                    "text": chunk_text,
                    "metadata": {
                        "source_file": filename,
                        "doc_title": doc_title,
                        "bylaw_number": bylaw_number,
                        "page_num": section["page_num"],
                        "section": section["header"],
                        "chunk_index": chunk_index,
                        "downloaded_date": downloaded_date,
                    }
                })
                chunk_index += 1

                overlap_sentences = []
                overlap_count = 0
                for s in reversed(buffer_sentences):
                    overlap_count += len(s.split())
                    overlap_sentences.insert(0, s)
                    if overlap_count >= CHUNK_OVERLAP:
                        break
                buffer_sentences = overlap_sentences
                buffer_word_count = overlap_count

        if buffer_sentences:
            chunk_text = f"{section['header']} — " + " ".join(buffer_sentences)
            chunks.append({
                "id": f"{filename}__chunk_{chunk_index}",
                "text": chunk_text,
                "metadata": {
                    "source_file": filename,
                    "doc_title": doc_title,
                    "bylaw_number": bylaw_number,
                    "page_num": section["page_num"],
                    "section": section["header"],
                    "chunk_index": chunk_index,
                    "downloaded_date": downloaded_date,
                }
            })
            chunk_index += 1

    return chunks


# ── Main ─────────────────────────────────────────────────────────────────────

def parse_pdf(pdf_path: Path) -> list[dict]:
    """Parse a single PDF and return its chunks."""
    print(f"  Parsing: {pdf_path.name}")
    pages = extract_pages(pdf_path)
    sections = split_into_sections(pages)
    chunks = chunk_sections(sections, pdf_path.name)
    print(f"  → {len(pages)} pages, {len(sections)} sections, {len(chunks)} chunks")
    return chunks


def parse_all_docs() -> list[dict]:
    """Parse every PDF in the docs/ directory."""
    pdfs = list(DOCS_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {DOCS_DIR}")
        return []

    all_chunks = []
    print(f"\nFound {len(pdfs)} PDFs to parse:\n")
    for pdf in pdfs:
        chunks = parse_pdf(pdf)
        all_chunks.extend(chunks)

    print(f"\nTotal chunks across all docs: {len(all_chunks)}")
    return all_chunks


if __name__ == "__main__":
    chunks = parse_all_docs()

    if chunks:
        for i in [10, 50, 100, 200]:
            if i < len(chunks):
                print(f"\n── Chunk {i} ──────────────────────────────")
                sample = chunks[i]
                print(f"Section: {sample['metadata']['section']}")
                print(f"Page:    {sample['metadata']['page_num']}")
                print(f"Text:    {sample['text'][:400]}")
                print(f"Ends with: ...{sample['text'][-100:]}")