"""
spot_check.py - Broader manual QA pass over parse.py's output.

Not part of the pipeline -- just a one-off script to sample chunks
more widely than the 4 hardcoded indices in parse.py's __main__ block,
so we can eyeball a real cross-section of the output before moving on
to embed.py.

Usage:
    python3 spot_check.py
"""

import random
import parse

random.seed(42)  # reproducible sample -- same chunks every run, easier to compare notes

def main():
    pdfs = list(parse.DOCS_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {parse.DOCS_DIR}")
        return

    all_chunks = []
    per_file_first_chunk = {}

    for pdf in sorted(pdfs):
        chunks = parse.parse_pdf(pdf)
        all_chunks.extend(chunks)
        if chunks:
            per_file_first_chunk[pdf.name] = chunks[0]

    print(f"\n{'=' * 70}")
    print(f"PART 1: First chunk from every file ({len(per_file_first_chunk)} files)")
    print(f"{'=' * 70}")
    for fname, chunk in per_file_first_chunk.items():
        print(f"\n--- {fname} ---")
        print(f"Section: {chunk['metadata']['section']}")
        print(f"Text:    {chunk['text'][:250]}")

    print(f"\n{'=' * 70}")
    print(f"PART 2: 15 random chunks from across the full {len(all_chunks)}-chunk set")
    print(f"{'=' * 70}")
    sample = random.sample(all_chunks, min(15, len(all_chunks)))
    for i, chunk in enumerate(sample):
        print(f"\n--- Random sample {i+1} ({chunk['metadata']['source_file']}) ---")
        print(f"Section: {chunk['metadata']['section']}")
        print(f"Page:    {chunk['metadata']['page_num']}")
        print(f"Text:    {chunk['text'][:300]}")

    print(f"\n{'=' * 70}")
    print(f"PART 3: Close look at Building Regulation Bylaw (the outlier: 336 sections)")
    print(f"{'=' * 70}")
    building_chunks = [c for c in all_chunks if "Building_Regulation" in c["metadata"]["source_file"] or "Building Regulation" in c["metadata"]["source_file"]]
    if building_chunks:
        print(f"Total chunks: {len(building_chunks)}")
        sample_indices = [0, len(building_chunks)//4, len(building_chunks)//2, 3*len(building_chunks)//4, len(building_chunks)-1]
        for idx in sample_indices:
            chunk = building_chunks[idx]
            print(f"\n--- Building Regulation chunk {idx} ---")
            print(f"Section: {chunk['metadata']['section']}")
            print(f"Page:    {chunk['metadata']['page_num']}")
            print(f"Text:    {chunk['text'][:300]}")
    else:
        print("Could not find Building Regulation Bylaw chunks -- check filename match.")


if __name__ == "__main__":
    main()