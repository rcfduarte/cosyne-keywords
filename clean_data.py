#!/usr/bin/env python3
"""
Clean Cosyne program book text files by removing non-abstract content.

Strips:
  - Page markers ("--- Page X ---")
  - Author index sections (detected by "Name, Initial., page_numbers" pattern density)
  - Participant lists (name + institution/email blocks)
  - Front matter (file headers, metadata lines, sponsor lists)
  - Standalone numbers (OCR artifacts from superscript affiliations)
  - Email addresses appearing on their own lines

Does NOT remove:
  - In-abstract references (part of the scientific content)
  - Author names/affiliations within abstracts (needed for keyword context)
  - Schedule/session headers (minimal word count impact)

Handles special cases:
  - 2004: Author index is mid-file (pages 30-39), followed by poster abstracts
  - 2005: Author index at line 13251 uses "Firstname Lastname" format (not "Last, F.")

Outputs cleaned word counts to stdout for comparison.
"""

import os
import re
import json
import sys

DATA_DIR = "data"
YEARS = list(range(2004, 2027))

# ── Detection patterns ────────────────────────────────────────────────────

PAGE_MARKER = re.compile(r'^---\s*Page\s+\d+\s*---')
STANDALONE_NUMBERS = re.compile(r'^\s*\d{1,3}\s*$')
EMAIL_LINE = re.compile(r'^\s*\S+@\S+\.\S+\s*$')

# Author index line: "Last, F.I., 12, 34, 56" or "Last, F., 12"
AUTHOR_INDEX_COMMA = re.compile(
    r'^[A-Z][a-zéèêëüöäïñ\'-]+,\s+[A-Z]\..*\d[\d,\s]*$'
)
# Author index line (2005 format): "Firstname M. Lastname" on its own line
AUTHOR_INDEX_NAME_ONLY = re.compile(
    r'^[A-Z][a-zéèêëüöäïñ\'-]+\s+(?:[A-Z]\.\s+)?[A-Z][a-zéèêëüöäïñ\'-]+$'
)

# Section headers marking start of non-abstract blocks
NON_ABSTRACT_HEADERS = re.compile(
    r'^(AUTHOR\s+INDEX|Author\s+Index|Participant\s+List|Author\s+list)',
    re.IGNORECASE
)

# Front matter: file metadata, source lines, extraction headers
FRONT_MATTER = re.compile(
    r'^(COSYNE\s+\d{4}\s*[-–]|Source:|Total pages:|={10,})',
    re.IGNORECASE
)

# Lines that indicate we're back in abstract territory
PROSE_MIN_LENGTH = 120  # characters — real abstract prose is at least this long


def detect_author_index_region(lines, start_line):
    """
    From start_line, scan forward to find the extent of an author index block.
    Returns end_line — the last line of the index.

    Uses a sliding window approach: tracks density of true index-pattern lines
    (not counting blanks/markers). When the density of real index entries drops
    below threshold in a window, the index has ended.
    """
    i = start_line
    end = start_line
    window = 10
    non_index_prose_count = 0

    while i < len(lines):
        line = lines[i].strip()

        # True index entry patterns (not blanks/markers)
        is_true_index = (
            AUTHOR_INDEX_COMMA.match(line)
            or AUTHOR_INDEX_NAME_ONLY.match(line)
            or EMAIL_LINE.match(line)
            or re.match(r'^[\d,\s]+$', line)  # page number continuations
        )

        is_filler = (
            not line
            or PAGE_MARKER.match(line)
            or STANDALONE_NUMBERS.match(line)
        )

        if is_true_index:
            end = i
            non_index_prose_count = 0
        elif is_filler:
            pass  # don't count blanks/markers either way
        else:
            # This is a non-index, non-filler line — potential prose
            non_index_prose_count += 1
            # If we've seen enough consecutive prose lines, the index is over.
            # Use a low threshold since early PDFs have short lines.
            if non_index_prose_count >= 5:
                break

        i += 1

    return end


def find_front_matter_end(lines):
    """Find where front matter ends. Returns first content line index."""
    # Skip file header lines (metadata, source, separators)
    i = 0
    while i < min(20, len(lines)):
        line = lines[i].strip()
        if FRONT_MATTER.match(line) or not line:
            i += 1
        else:
            break
    return i


def clean_file(year):
    """Clean a single year's data file."""
    fpath = os.path.join(DATA_DIR, f"cosyne_{year}.txt")
    if not os.path.exists(fpath):
        return 0, 0, ""

    with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    original_wc = len(text.split())
    lines = text.split('\n')
    skip = set()

    # 1. Skip front matter (file headers/metadata)
    fm_end = find_front_matter_end(lines)
    for i in range(fm_end):
        skip.add(i)

    # 2. Find and mark author index / participant list sections
    i = fm_end
    while i < len(lines):
        line = lines[i].strip()

        if NON_ABSTRACT_HEADERS.match(line):
            # Found an author index or participant list header
            region_end = detect_author_index_region(lines, i)
            for j in range(i, region_end + 1):
                skip.add(j)
            i = region_end + 1
            continue

        # Also detect author index blocks without explicit headers
        # (check density of index-pattern lines in a window)
        if not line:
            i += 1
            continue

        window = 8
        if i + window <= len(lines):
            matches = sum(
                1 for j in range(i, i + window)
                if AUTHOR_INDEX_COMMA.match(lines[j].strip())
            )
            if matches >= 5:
                region_end = detect_author_index_region(lines, i)
                for j in range(i, region_end + 1):
                    skip.add(j)
                i = region_end + 1
                continue

        i += 1

    # 3. Build cleaned output, also removing per-line noise
    cleaned = []
    for i, line in enumerate(lines):
        if i in skip:
            continue

        stripped = line.strip()

        # Skip page markers
        if PAGE_MARKER.match(stripped):
            continue

        # Skip standalone numbers (superscript affiliation artifacts)
        if STANDALONE_NUMBERS.match(stripped):
            continue

        # Skip standalone email lines (from participant data)
        if EMAIL_LINE.match(stripped):
            continue

        # Collapse multiple blank lines
        if not stripped:
            if cleaned and cleaned[-1].strip():
                cleaned.append('')
            continue

        cleaned.append(line)

    cleaned_text = '\n'.join(cleaned)
    cleaned_wc = len(cleaned_text.split())

    return original_wc, cleaned_wc, cleaned_text


def main():
    print(f"{'Year':<6} {'Original':>10} {'Cleaned':>10} {'Removed':>10} {'%':>6}")
    print("-" * 38)

    results = {}
    for year in YEARS:
        orig_wc, clean_wc, cleaned_text = clean_file(year)
        removed = orig_wc - clean_wc
        pct = (removed / orig_wc * 100) if orig_wc > 0 else 0
        print(f"{year:<6} {orig_wc:>10,} {clean_wc:>10,} {removed:>10,} {pct:>5.1f}%")
        results[year] = {
            "original": orig_wc,
            "cleaned": clean_wc,
            "removed": removed,
            "pct_removed": round(pct, 1),
        }

    # Save comparison
    with open("data_cleaning_comparison.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved to data_cleaning_comparison.json")

    if "--apply" in sys.argv:
        print("\nApplying cleaned data to files...")
        for year in YEARS:
            _, _, cleaned_text = clean_file(year)
            fpath = os.path.join(DATA_DIR, f"cosyne_{year}.txt")
            with open(fpath, "w", encoding="utf-8") as f:
                f.write(cleaned_text)
            print(f"  {fpath}")
        print("Done.")


if __name__ == "__main__":
    main()
