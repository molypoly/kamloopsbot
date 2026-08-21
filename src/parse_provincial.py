"""
parse_provincial.py - Provincial Act Parser & Chunker for KamloopsBot
Fetches BC statutes from the BC Laws CiviX XML API and splits them
into sentence-aware chunks with metadata preserved for citations.

Unlike parse.py (which works from PDF text and has to guess at
section boundaries), this works from structured XML where section
boundaries are already explicit — no TOC-detection or heuristic
section-splitting needed.

Adapted from KelownaBot's parse_provincial.py -- the only change is
the User-Agent string in fetch_act_xml(). Everything else is
unchanged: BC provincial law (Residential Tenancy Act, Motor Vehicle
Act, etc.) applies identically across every BC municipality, so this
file needed no Kamloops-specific logic at all.
"""

import re
import requests
import xml.etree.ElementTree as ET
from datetime import datetime
import hashlib
import json
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"
PROVINCIAL_HASHES_FILE = DATA_DIR / "provincial_hashes.json"

# ── Configuration ────────────────────────────────────────────────────────────

BASE_URL = "https://www.bclaws.gov.bc.ca/civix/document/id/complete/statreg/{doc_path}/xml"

NS = {
    "act": "http://www.gov.bc.ca/2013/legislation/act",
    "bcl": "http://www.gov.bc.ca/2013/bclegislation",
    "in": "http://www.qp.gov.bc.ca/2013/inline",
    "reg": "http://www.gov.bc.ca/2013/legislation/regulation",
}

CHUNK_SIZE = 500        # target words per chunk — matches parse.py
CHUNK_OVERLAP = 150     # words of overlap between chunks — matches parse.py

# Each value is the exact, verified CiviX path that returns the full act
# in one fetch — acts don't all publish the same way (compare Motor
# Vehicle Act's multi-part "_00_multi" vs. Residential Tenancy Act's
# single bundled document), so these are hand-confirmed, not guessed.
KNOWN_ACTS = {
    "Motor Vehicle Act": "96318_00_multi",
    "Residential Tenancy Act": "02078_01",
    "Strata Property Act": "98043_00_multi",
    "Manufactured Home Park Tenancy Act": "02077_01",
}

# Known regulations and their CiviX document paths — regulations use a
# different root structure than acts (root tag <regulation>, content
# blocks are <reg:content> not <act:content>), so they get their own
# parse function even though the underlying section/paragraph structure
# (and therefore render()/chunk_section_text()) is shared.
KNOWN_REGULATIONS = {
    "Motor Vehicle Act Regulations": "26_58_00_multi",
}


# ── Fetching ─────────────────────────────────────────────────────────────────

def fetch_act_xml(document_path: str) -> str:
    """Fetch the full XML for a BC act by its exact, verified CiviX document path."""
    url = BASE_URL.format(doc_path=document_path)
    resp = requests.get(url, headers={"User-Agent": "KamloopsBot research project - Digitize Okanagan"})
    resp.encoding = "utf-8"
    resp.raise_for_status()
    return resp.text


# ── Rendering ────────────────────────────────────────────────────────────────

def _local_tag(elem) -> str:
    return elem.tag.split("}")[-1]


def render(elem) -> str:
    """
    Recursively render an element's text, inserting (label) markers for
    any child that carries its own <bcl:num> — this generically covers
    lettered paragraphs, numbered subsections, definitions, etc. without
    needing to hardcode every possible tag name.
    """
    parts = []
    if elem.text and elem.text.strip():
        parts.append(elem.text.strip())

    for child in elem:
        tag = _local_tag(child)

        if tag in ("num", "marginalnote"):
            pass  # consumed separately by the caller, skip to avoid duplication
        elif tag == "term":
            term_text = "".join(child.itertext()).strip()
            parts.append(f'"{term_text}"')
        else:
            num_child = child.find("bcl:num", NS)
            label = f"({num_child.text.strip()}) " if num_child is not None and num_child.text else ""
            inner = render(child)
            if label or inner:
                parts.append(f"{label}{inner}".strip())

        if child.tail and child.tail.strip():
            parts.append(child.tail.strip())

    return " ".join(p for p in parts if p)


# ── Chunking ─────────────────────────────────────────────────────────────────

def split_sentences(text: str) -> list[str]:
    sentences = re.split(r'(?<=[.;])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip()]


def chunk_section_text(text: str) -> list[str]:
    """Split section text into CHUNK_SIZE-word pieces with overlap, same
    accumulation approach as parse.py's chunk_sections(). Sections under
    CHUNK_SIZE are returned as a single chunk."""
    words = text.split()
    if len(words) <= CHUNK_SIZE:
        return [text]

    sentences = split_sentences(text)
    chunks = []
    buffer_sentences = []
    buffer_word_count = 0

    for sentence in sentences:
        buffer_sentences.append(sentence)
        buffer_word_count += len(sentence.split())

        if buffer_word_count >= CHUNK_SIZE:
            chunks.append(" ".join(buffer_sentences))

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
        chunks.append(" ".join(buffer_sentences))

    return chunks


# ── Parsing ──────────────────────────────────────────────────────────────────

def parse_act(document_id: str, act_title: str | None = None) -> list[dict]:
    """
    Fetch and parse a BC act into chunks. Returns a list of dicts in the
    same {id, text, metadata} shape as parse.py's chunk_sections(), plus
    a jurisdiction field so it can share a ChromaDB collection with the
    municipal bylaw chunks.
    """
    print(f"  Fetching act {document_id}...")
    xml_text = fetch_act_xml(document_id)

    root = ET.fromstring(xml_text)
    title = act_title or root.findtext("act:title", default="Unknown Act", namespaces=NS)
    chapter = root.findtext("act:chapter", default="", namespaces=NS)
    downloaded_date = datetime.now().strftime("%Y-%m-%d")

    parts = root.findall("act:content", NS)
    print(f"  Parsing: {title} — {len(parts)} parts found")

    chunks = []
    chunk_index = 0

    for part in parts:
        part_title = part.get("postfix", "")
        sections = part.findall(".//bcl:section", NS)

        for section in sections:
            section_num = section.findtext("bcl:num", default="", namespaces=NS)
            section_heading = section.findtext("bcl:marginalnote", default="", namespaces=NS)

            rendered = " ".join(render(section).split())
            if not rendered:
                continue

            if part_title:
                prefix = f"{title}, {part_title}, Section {section_num} — {section_heading}: "
            else:
                prefix = f"{title}, Section {section_num} — {section_heading}: "

            for piece in chunk_section_text(rendered):
                chunk_text = prefix + piece
                chunks.append({
                    "id": f"provincial_{document_id}__chunk_{chunk_index}",
                    "text": chunk_text,
                    "metadata": {
                        "source_file": f"{document_id}.xml",
                        "doc_title": title,
                        "jurisdiction": "provincial",
                        "chapter": chapter,
                        "part_title": part_title,
                        "section_num": section_num,
                        "section_heading": section_heading,
                        "chunk_index": chunk_index,
                        "downloaded_date": downloaded_date,
                    }
                })
                chunk_index += 1

    print(f"  → {len(chunks)} chunks produced")
    return chunks


def parse_known_act(name: str) -> list[dict]:
    """Convenience wrapper — parse_act() by name using the KNOWN_ACTS lookup."""
    if name not in KNOWN_ACTS:
        raise ValueError(f"Unknown act {name!r}. Known acts: {list(KNOWN_ACTS)}")
    return parse_act(KNOWN_ACTS[name], act_title=name)

def parse_regulation(document_path: str, reg_title: str | None = None) -> list[dict]:
    """
    Fetch and parse a BC regulation into chunks. Same chunk shape as
    parse_act(), but reads the regulation-specific root structure
    (reg:content blocks instead of act:content, different metadata
    field names) confirmed via direct inspection of the real XML.
    """
    print(f"  Fetching regulation {document_path}...")
    xml_text = fetch_act_xml(document_path)

    root = ET.fromstring(xml_text)
    title = reg_title or root.findtext("reg:title", default="Unknown Regulation", namespaces=NS)
    regnum = root.findtext("reg:regnum", default="", namespaces=NS)
    parent_act = root.findtext("reg:acttitle", default="", namespaces=NS)
    downloaded_date = datetime.now().strftime("%Y-%m-%d")

    parts = root.findall("reg:content", NS)
    print(f"  Parsing: {title} — {len(parts)} parts found")

    chunks = []
    chunk_index = 0

    for part in parts:
        part_title = part.get("postfix", "")
        sections = part.findall(".//bcl:section", NS)

        for section in sections:
            section_num = section.findtext("bcl:num", default="", namespaces=NS)
            section_heading = section.findtext("bcl:marginalnote", default="", namespaces=NS)

            rendered = " ".join(render(section).split())
            if not rendered:
                continue

            if part_title:
                prefix = f"{title}, {part_title}, Section {section_num} — {section_heading}: "
            else:
                prefix = f"{title}, Section {section_num} — {section_heading}: "

            for piece in chunk_section_text(rendered):
                chunk_text = prefix + piece
                chunks.append({
                    "id": f"provincial_reg_{document_path}__chunk_{chunk_index}",
                    "text": chunk_text,
                    "metadata": {
                        "source_file": f"{document_path}.xml",
                        "doc_title": title,
                        "jurisdiction": "provincial",
                        "regnum": regnum,
                        "parent_act": parent_act,
                        "part_title": part_title,
                        "section_num": section_num,
                        "section_heading": section_heading,
                        "chunk_index": chunk_index,
                        "downloaded_date": downloaded_date,
                    }
                })
                chunk_index += 1

    print(f"  → {len(chunks)} chunks produced")
    return chunks


def parse_known_regulation(name: str) -> list[dict]:
    """Convenience wrapper — parse_regulation() by name using the KNOWN_REGULATIONS lookup."""
    if name not in KNOWN_REGULATIONS:
        raise ValueError(f"Unknown regulation {name!r}. Known regulations: {list(KNOWN_REGULATIONS)}")
    return parse_regulation(KNOWN_REGULATIONS[name], reg_title=name)

def _load_provincial_hashes() -> dict:
    if PROVINCIAL_HASHES_FILE.exists():
        return json.loads(PROVINCIAL_HASHES_FILE.read_text())
    return {}


def _save_provincial_hashes(hashes: dict):
    DATA_DIR.mkdir(exist_ok=True)
    PROVINCIAL_HASHES_FILE.write_text(json.dumps(hashes, indent=2))


def check_provincial_updates() -> list[tuple[str, str]]:
    """Fetch every known act and regulation, hash the raw XML, and compare
    against the last known hash. Returns (name, kind) tuples — kind is
    "act" or "regulation" — for anything new or changed. Doesn't parse
    or embed anything itself; re-embedding needs the old chunks deleted
    first, which is main.py's job, not this function's."""
    hashes = _load_provincial_hashes()
    changed = []

    for name, document_id in KNOWN_ACTS.items():
        xml_text = fetch_act_xml(document_id)
        new_hash = hashlib.md5(xml_text.encode("utf-8")).hexdigest()
        if hashes.get(document_id) != new_hash:
            changed.append((name, "act"))
        hashes[document_id] = new_hash

    for name, document_path in KNOWN_REGULATIONS.items():
        xml_text = fetch_act_xml(document_path)
        new_hash = hashlib.md5(xml_text.encode("utf-8")).hexdigest()
        if hashes.get(document_path) != new_hash:
            changed.append((name, "regulation"))
        hashes[document_path] = new_hash

    _save_provincial_hashes(hashes)
    return changed


# ── Main (standalone test) ────────────────────────────────────────────────────

if __name__ == "__main__":
    chunks = parse_known_act("Motor Vehicle Act")

    print(f"\nTotal chunks: {len(chunks)}")

    for i in [0, 5, 50, 200]:
        if i < len(chunks):
            print(f"\n── Chunk {i} ──────────────────────────────")
            sample = chunks[i]
            print(f"Section: {sample['metadata']['section_heading']} "
                  f"(Part: {sample['metadata']['part_title']}, "
                  f"§{sample['metadata']['section_num']})")
            print(f"Text:    {sample['text'][:400]}")