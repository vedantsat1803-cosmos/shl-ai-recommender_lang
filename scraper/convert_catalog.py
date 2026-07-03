"""
convert_catalog.py
-------------------
Maps the raw scraper output schema (entity_id/name/link/keys/remote/adaptive/...)
onto the app's CatalogItem schema (id/name/url/test_type letters/remote_testing bool/
adaptive_irt bool/...). Run after scrape_catalog.py, or directly on data/raw/catalog_raw.json.

Usage:
    python scraper/convert_catalog.py --in data/raw/catalog_raw.json --out data/catalog.json
"""
import argparse
import json
import re
from pathlib import Path
from urllib.parse import urlparse

KEY_TO_LETTER = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Biodata & Situational Judgement": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}


def slug_from_url(url: str) -> str:
    path = urlparse(url).path.rstrip("/")
    return path.split("/")[-1] if path else url


def parse_duration(raw: str):
    if not raw:
        return None
    m = re.search(r"(\d+)", raw)
    return int(m.group(1)) if m else None


def convert_item(raw: dict) -> dict:
    keys = raw.get("keys", [])
    test_type = [KEY_TO_LETTER[k] for k in keys if k in KEY_TO_LETTER]
    # de-dup while preserving order
    seen = set()
    test_type = [t for t in test_type if not (t in seen or seen.add(t))]
    if not test_type:
        test_type = ["K"]  # conservative fallback; never leave empty

    return {
        "id": raw.get("entity_id") or slug_from_url(raw["link"]),
        "name": raw["name"].strip(),
        "url": raw["link"],
        "description": (raw.get("description") or "").strip(),
        "test_type": test_type,
        "job_levels": raw.get("job_levels", []),
        "languages": raw.get("languages", []),
        "remote_testing": str(raw.get("remote", "")).lower() == "yes",
        "adaptive_irt": str(raw.get("adaptive", "")).lower() == "yes",
        "duration_minutes": parse_duration(raw.get("duration", "")),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="infile", default="data/raw/catalog_raw.json")
    ap.add_argument("--out", dest="outfile", default="data/catalog.json")
    args = ap.parse_args()

    raw_items = json.loads(Path(args.infile).read_text(encoding="utf-8"))
    converted, seen_ids, dropped = [], set(), 0
    for raw in raw_items:
        try:
            item = convert_item(raw)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] skipping malformed row ({e}): {raw.get('name', '?')}")
            dropped += 1
            continue
        if item["id"] in seen_ids:
            dropped += 1
            continue
        seen_ids.add(item["id"])
        converted.append(item)

    Path(args.outfile).write_text(json.dumps(converted, indent=2), encoding="utf-8")
    print(f"[done] wrote {len(converted)} items to {args.outfile} ({dropped} dropped/deduped)")


if __name__ == "__main__":
    main()
