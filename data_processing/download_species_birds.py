"""Download worldwide XC recordings for taiwan_species.txt into data/audio/data.

Set XENO_CANTO_API_KEY and run: python3 data_processing/download_species_birds.py
Rerun to resume. The 1,000-recording species cap includes audio already on disk.
Try A, then B, then C. If still below 200, try D, then E, then unrated until reaching 200.
"""
import json
import logging
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlencode

from download_taiwan_birds import API, fetch, save

HERE = Path(__file__).resolve().parent
AUDIO = HERE.parent / "data" / "audio"
LIMIT = 1000


def quality_records(genus, epithet, grade, key):
    query = f"grp:birds gen:{genus} sp:{epithet}"
    if grade != "unrated":
        query += f" q:{grade}"
    page = 1
    while True:
        params = urlencode(dict(query=query, key=key, page=page))
        result = fetch(f"{API}?{params}", json.load, f"{genus} {epithet}, grade {grade}, page {page}")
        for record in result["recordings"]:
            quality = (record.get("q") or "").strip().upper()
            if quality in {"", "NO SCORE", "UNRATED", "?"}:
                quality = "unrated"
            if (record["gen"], record["sp"], quality) == (genus, epithet, grade):
                yield record
        if page >= int(result["numPages"]):
            return
        page += 1


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    key = os.environ.get("XENO_CANTO_API_KEY")
    if not key:
        sys.exit("Set XENO_CANTO_API_KEY before running.")
    names = (HERE / "taiwan_species.txt").read_text().splitlines()
    seen = set()
    by_species = defaultdict(set)
    for path in AUDIO.rglob("XC*.*"):
        if (re.fullmatch(r"XC\d+", path.stem) and path.suffix.lower() != ".json"
                and path.is_file() and path.stat().st_size):
            seen.add(path.stem)
            by_species[path.parent.name.replace("_", " ")].add(path.stem)

    failures = 0
    for species in names:
        genus, epithet = species.split()
        ids = by_species[species]
        logging.info("%s: %d already on disk", species, len(ids))
        for grade in ("A", "B", "C", "D", "E", "unrated"):
            target = LIMIT if grade in "ABC" else 200
            if len(ids) >= target:
                break
            for record in quality_records(genus, epithet, grade, key):
                stem = f"XC{int(record['id'])}"
                if stem in seen or record.get("file") in (None, "", "restricted_species"):
                    continue
                try:
                    save(record, AUDIO / "data")
                except (OSError, ValueError, EOFError) as exc:
                    logging.error("%s: %s", stem, exc)
                    failures += 1
                    continue
                seen.add(stem)
                ids.add(stem)
                if len(ids) >= target:
                    break
        logging.info("%s: %d recordings retained", species, len(ids))
    if failures:
        sys.exit(f"{failures} failed downloads; rerun to retry.")


if __name__ == "__main__":
    main()
