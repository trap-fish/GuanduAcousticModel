"""Download Taiwan bird recordings: set XENO_CANTO_API_KEY, then run this file."""

import json
import logging
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from threading import Event, Thread
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin
from urllib.request import Request, urlopen

DATA = Path(__file__).resolve().parent / "data"
API = "https://xeno-canto.org/api/3/recordings"


def fetch(url, consume, label):
    logging.info("%s", label)
    finished = Event()
    started = time.monotonic()

    def report_wait():
        while not finished.wait(15):
            logging.info("%s — still waiting (%ds elapsed)", label, time.monotonic() - started)

    reporter = Thread(target=report_wait, daemon=True)
    reporter.start()
    try:
        return fetch_with_retries(url, consume, label)
    finally:
        finished.set()
        reporter.join()


def fetch_with_retries(url, consume, label):
    """Retry transient failures, restarting the response handler each time."""
    for attempt in range(5):
        time.sleep(1)
        try:
            with urlopen(Request(url, headers={"User-Agent": "TaiwanBirdnetDataset/1.0"}),
                         timeout=90) as response:
                return consume(response)
        except HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504) or attempt == 4:
                raise
            delay = exc.headers.get("Retry-After", "")
        except (URLError, TimeoutError, ConnectionError, EOFError):
            if attempt == 4:
                raise
            delay = ""
        seconds = int(delay) if delay.isdigit() else 2 ** attempt
        logging.warning("%s — retry %d/4 after %ds backoff", label, attempt + 1, seconds)
        time.sleep(seconds)


def save(record, data_dir=DATA):
    species = " ".join(record[field].strip() for field in ("gen", "sp"))
    folder = data_dir / re.sub(r"[^\w-]+", "_", species).strip("_")
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"XC{int(record['id'])}"
    suffix = Path(record.get("file-name") or "").suffix.lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
        suffix = ".audio"
    target = folder / (stem + suffix)

    def copy_audio(response):
        if response.headers.get_content_type() in ("text/html", "application/json"):
            raise ValueError("expected audio, received an error page")
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
            path = Path(tmp.name)
        try:
            with path.open("wb") as output:
                shutil.copyfileobj(response, output)
            size = path.stat().st_size
            expected = response.headers.get("Content-Length")
            if not size or (expected and size != int(expected)):
                raise EOFError("incomplete recording")
            path.replace(target)
        finally:
            path.unlink(missing_ok=True)

    downloaded = not target.exists() or not target.stat().st_size
    if downloaded:
        if not record.get("file") or record["file"] == "restricted_species":
            raise ValueError("no public download URL")
        fetch(urljoin("https://xeno-canto.org/", record["file"]), copy_audio,
              f"Downloading {stem} ({species})")
    # Preserve attribution, licence, and the original recording metadata.
    metadata = folder / (stem + ".json")
    if not metadata.exists():
        with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False,
                                         encoding="utf-8") as tmp:
            json.dump(record, tmp, ensure_ascii=False, indent=2)
        Path(tmp.name).replace(metadata)
    return downloaded


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    key = os.environ.get("XENO_CANTO_API_KEY")
    if not key:
        sys.exit("Set XENO_CANTO_API_KEY to your xeno-canto API v3 key.")
    page = 1
    failures = 0
    downloaded = existing = 0
    logging.info("Saving Taiwan bird recordings to %s", DATA)
    while True:
        params = urlencode({"query": 'grp:birds cnt:Taiwan', "key": key, "page": page})
        result = fetch(f"{API}?{params}", json.load, f"Fetching API page {page}")
        records = result["recordings"]
        logging.info("Page %d/%s: %d recordings", page, result["numPages"], len(records))
        for index, record in enumerate(records, 1):
            try:
                if save(record):
                    downloaded += 1
                    status = "saved"
                else:
                    existing += 1
                    status = "already on disk"
                logging.info("Page %d [%d/%d] XC%s: %s", page, index, len(records),
                             record["id"], status)
            except (OSError, ValueError, EOFError) as exc:
                logging.error("Page %d [%d/%d] XC%s: %s", page, index, len(records),
                              record.get("id"), exc)
                failures += 1
        if page >= int(result["numPages"]):
            break
        page += 1
    logging.info("Finished: %d downloaded, %d already on disk, %d failed",
                 downloaded, existing, failures)
    if failures:
        sys.exit(f"{failures} recording(s) failed. Rerun to retry missing files.")


if __name__ == "__main__":
    main()
