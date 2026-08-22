"""
check_overlap.py - Check how much text two PDFs share in common.

Useful for confirming whether an "Appendix" or "Schedule" file is a
genuine standalone attachment, or just a duplicate extract of content
already inside a larger combined file (the same pattern found in
Zoning Bylaw 55's Division wrapper files).

Usage:
    python3 check_overlap.py "file_a.pdf" "file_b.pdf"
"""

import subprocess
import sys


def extract_text(pdf_path: str) -> str:
    result = subprocess.run(
        ["pdftotext", pdf_path, "-"],
        capture_output=True, text=True, check=True
    )
    return result.stdout


def meaningful_lines(text: str) -> set[str]:
    """Lines worth comparing -- skip blanks and very short lines (page
    numbers, single words) that would produce false-positive matches."""
    return {
        line.strip() for line in text.splitlines()
        if len(line.strip()) >= 25
    }


def main():
    if len(sys.argv) != 3:
        print("Usage: python3 check_overlap.py file_a.pdf file_b.pdf")
        sys.exit(1)

    path_a, path_b = sys.argv[1], sys.argv[2]

    text_a = extract_text(path_a)
    text_b = extract_text(path_b)

    lines_a = meaningful_lines(text_a)
    lines_b = meaningful_lines(text_b)

    if not lines_a or not lines_b:
        print("One of the files produced no meaningful text -- can't compare.")
        return

    # Compare the smaller set against the larger one, since a genuine
    # "extract" relationship means the smaller file's lines should
    # mostly all appear in the larger file, not the reverse.
    smaller_name, smaller_lines, larger_name, larger_lines = (
        (path_a, lines_a, path_b, lines_b) if len(lines_a) <= len(lines_b)
        else (path_b, lines_b, path_a, lines_a)
    )

    overlap = smaller_lines & larger_lines
    pct = 100 * len(overlap) / len(smaller_lines)

    print(f"Smaller file: {smaller_name} ({len(smaller_lines)} meaningful lines)")
    print(f"Larger file:  {larger_name} ({len(larger_lines)} meaningful lines)")
    print(f"\nOverlap: {len(overlap)}/{len(smaller_lines)} lines ({pct:.0f}%) of the smaller file's content also appears in the larger file.")
    print()

    if pct >= 70:
        print("HIGH OVERLAP — likely a duplicate/extract situation, same as Zoning Bylaw 55's Divisions.")
        print(f"Consider keeping only one of these two files.")
    elif pct <= 20:
        print("LOW OVERLAP — these look like genuinely separate documents. Safe to keep both.")
    else:
        print("PARTIAL OVERLAP — ambiguous, worth a manual look at a few of the matching lines below.")

    if 0 < pct < 70:
        print("\nSample matching lines:")
        for line in list(overlap)[:5]:
            print(f"  {line[:100]}")


if __name__ == "__main__":
    main()