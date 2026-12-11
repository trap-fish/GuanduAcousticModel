"""Download worldwide XC recordings for taiwan_species.txt into data/audio/data.

Set XENO_CANTO_API_KEY and run: python3 data_processing/download_species_birds.py
Rerun to resume. The 1,000-recording species cap includes audio already on disk.
Try A, then B, then C. If still below 200, try D, then E, then unrated until reaching 200.
"""
import argparse
import json
import logging
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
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


def duration_seconds(value):
    """XC supplies m:ss or h:mm:ss. Unknown durations use the long-file rule."""
    parts = str(value or "").strip().split(":")
    if not 1 <= len(parts) <= 3 or not all(part.isdigit() for part in parts):
        return float("inf")
    seconds = 0
    for part in parts:
        seconds = seconds * 60 + int(part)
    return seconds


def download_candidates(records, ids, seen, target, pool, workers):
    """Reserve at most the remaining slots; only successful saves count."""
    failures = 0
    records = iter(records)
    while len(ids) < target:
        batch = {}
        for record in records:
            stem = f"XC{int(record['id'])}"
            if stem in seen or stem in batch or record.get("file") in (None, "", "restricted_species"):
                continue
            batch[stem] = pool.submit(save, record, AUDIO / "data")
            if len(batch) >= min(workers, target - len(ids)):
                break
        if not batch:
            break
        for stem, future in batch.items():
            try:
                future.result()
            except (OSError, ValueError, EOFError) as exc:
                logging.error("%s: %s", stem, exc)
                failures += 1
            else:
                ids.add(stem)
                seen.add(stem)
    return failures


def collect_species(species, key, ids, seen, pool, workers):
    genus, epithet = species.split()
    failures = 0
    for grades, target in [(("A", "B", "C"), LIMIT), (("D", "E", "unrated"), 200)]:
        deferred = []

        def short_records():
            for grade in grades:
                for record in quality_records(genus, epithet, grade, key):
                    if duration_seconds(record.get("length")) <= 300:
                        yield record
                    elif len(ids) < min(500, target):
                        deferred.append(record)

        failures += download_candidates(short_records(), ids, seen, target, pool, workers)
        failures += download_candidates(deferred, ids, seen, min(500, target), pool, workers)
    return failures


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, help="Concurrent recording downloads (default: 4)")
    workers = parser.parse_args().workers
    if workers < 1:
        parser.error("--workers must be positive")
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
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for species in names:
            ids = by_species[species]
            logging.info("%s: %d already on disk", species, len(ids))
            failures += collect_species(species, key, ids, seen, pool, workers)
            logging.info("%s: %d recordings retained", species, len(ids))
    if failures:
        sys.exit(f"{failures} failed downloads; rerun to retry.")


if __name__ == "__main__":
    main()
