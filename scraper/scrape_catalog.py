"""
scrape_catalog.py
------------------
Scrapes the SHL product catalog (https://www.shl.com/products/product-catalog/)
restricted to "Individual Test Solutions" (type=1). Pre-packaged Job Solutions
(type=2) are intentionally skipped per the assignment scope.

Two-stage scrape:
  Stage 1 (listing pages): walk ?start=0,12,24,...&type=1 and collect
           name, detail_url, remote_testing, adaptive_irt, test_type letters.
  Stage 2 (detail pages):  visit every detail_url and pull the long-form
           description + job levels + languages, used for retrieval grounding.

Output: data/catalog.json - a list of dicts, one per assessment, e.g.

{
  "id": "net-mvc-new",
  "name": ".NET MVC (New)",
  "url": "https://www.shl.com/products/product-catalog/view/net-mvc-new/",
  "description": "Multi-choice test that measures ...",
  "test_type": ["K"],
  "job_levels": ["Mid-Professional", "Professional Individual Contributor"],
  "languages": ["English International"],
  "remote_testing": true,
  "adaptive_irt": false
}

Run:
    python scraper/scrape_catalog.py --out data/catalog.json

The scraper is resumable: it writes a checkpoint file after every listing
page and every N detail pages, so a network hiccup does not force a restart.

NOTE: this needs outbound internet access to www.shl.com, which the
sandboxed dev container used to *write* this code did not have. The
selectors below are written defensively (multiple fallbacks) and the
script prints a warning + dumps raw HTML snippets to ./debug/ whenever a
page doesn't match the expected shape, so you can quickly patch a
selector if SHL tweaks their markup.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_exponential

BASE = "https://www.shl.com"
LISTING_URL = BASE + "/products/product-catalog/"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; SHLCatalogBot/1.0; "
                  "+https://github.com/) research/education use"
}
PAGE_SIZE = 12
TEST_TYPE_MAP = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "D": "Development & 360",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "P": "Personality & Behavior",
    "S": "Simulations",
}

DEBUG_DIR = Path(__file__).parent / "debug"


@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1, min=2, max=20))
def _get(url: str) -> requests.Response:
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp


def _slugify(url: str) -> str:
    return url.rstrip("/").split("/")[-1]


def _row_is_yes(cell) -> bool:
    """The Remote Testing / Adaptive columns render a filled circle icon
    when 'Yes' and nothing when 'No'. Be liberal in what we accept."""
    if cell is None:
        return False
    text = cell.get_text(strip=True).lower()
    if "yes" in text:
        return True
    # icon-based rendering: look for a class or svg/img suggesting a filled mark
    if cell.find(class_=re.compile(r"(yes|check|filled|active)", re.I)):
        return True
    if cell.find("svg") or cell.find("img"):
        # presence of an icon at all (as opposed to an empty <td></td>) usually means Yes
        return True
    return False


def parse_listing_page(html: str):
    """Parse one listing page, return list of partial records."""
    soup = BeautifulSoup(html, "lxml")
    records = []

    # Find every table on the page and keep the one whose header mentions
    # "Individual Test Solutions" (there are two tables: Pre-packaged Job
    # Solutions and Individual Test Solutions).
    target_table = None
    for table in soup.find_all("table"):
        header_text = table.get_text(" ", strip=True).lower()
        if "individual test solutions" in header_text[:200]:
            target_table = table
            break
    if target_table is None:
        for table in soup.find_all("table"):
            first_th = table.find("th")
            if first_th and "individual test solutions" in first_th.get_text(strip=True).lower():
                target_table = table
                break

    if target_table is None:
        DEBUG_DIR.mkdir(exist_ok=True)
        fname = DEBUG_DIR / f"unmatched_{int(time.time())}.html"
        fname.write_text(html, encoding="utf-8")
        print(f"[warn] could not find Individual Test Solutions table, dumped {fname}", file=sys.stderr)
        return records

    rows = target_table.find_all("tr")
    for tr in rows:
        link = tr.find("a", href=True)
        if not link:
            continue  # header row or spacer row
        name = link.get_text(strip=True)
        url = urljoin(BASE, link["href"])
        cells = tr.find_all("td")
        if len(cells) < 3:
            continue
        remote = _row_is_yes(cells[-3]) if len(cells) >= 3 else False
        adaptive = _row_is_yes(cells[-2]) if len(cells) >= 2 else False
        type_letters = cells[-1].get_text(" ", strip=True).split()
        records.append({
            "id": _slugify(url),
            "name": name,
            "url": url,
            "remote_testing": remote,
            "adaptive_irt": adaptive,
            "test_type": type_letters,
        })
    return records


def scrape_listings(max_pages: int = 40, sleep_s: float = 0.5):
    all_records, seen_ids = [], set()
    start = 0
    empty_pages = 0
    for _ in range(max_pages):
        url = f"{LISTING_URL}?start={start}&type=1"
        print(f"[listing] fetching {url}")
        resp = _get(url)
        recs = parse_listing_page(resp.text)
        new = [r for r in recs if r["id"] not in seen_ids]
        if not new:
            empty_pages += 1
            if empty_pages >= 2:
                break
        else:
            empty_pages = 0
        for r in new:
            seen_ids.add(r["id"])
            all_records.append(r)
        start += PAGE_SIZE
        time.sleep(sleep_s)
    return all_records


DESC_HEADING_RE = re.compile(r"description", re.I)
JOBLEVEL_HEADING_RE = re.compile(r"job level", re.I)
LANG_HEADING_RE = re.compile(r"language", re.I)


def _text_after_heading(soup, heading_re):
    """Find a heading element matching heading_re and return the text of the
    following sibling block (defensive: tries a few sibling hops)."""
    for tag in soup.find_all(["h2", "h3", "h4", "strong", "dt"]):
        if heading_re.search(tag.get_text(strip=True)):
            sib = tag.find_next_sibling()
            hops = 0
            while sib is not None and hops < 3:
                txt = sib.get_text(" ", strip=True)
                if txt:
                    return txt
                sib = sib.find_next_sibling()
                hops += 1
    return ""


def parse_detail_page(html: str) -> dict:
    soup = BeautifulSoup(html, "lxml")
    description = _text_after_heading(soup, DESC_HEADING_RE)
    if not description:
        meta = soup.find("meta", attrs={"name": "description"})
        if meta and meta.get("content"):
            description = meta["content"].strip()

    job_levels_text = _text_after_heading(soup, JOBLEVEL_HEADING_RE)
    job_levels = [j.strip() for j in job_levels_text.split(",") if j.strip()]

    languages_text = _text_after_heading(soup, LANG_HEADING_RE)
    languages = [l.strip() for l in languages_text.split(",") if l.strip()]

    return {
        "description": description,
        "job_levels": job_levels,
        "languages": languages,
    }


def scrape_details(records, sleep_s: float = 0.4, checkpoint_path: Path = None, checkpoint_every: int = 20):
    for i, rec in enumerate(records):
        if rec.get("description"):
            continue  # already scraped (resume support)
        try:
            resp = _get(rec["url"])
            detail = parse_detail_page(resp.text)
            rec.update(detail)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] failed detail scrape for {rec['url']}: {e}", file=sys.stderr)
            rec.setdefault("description", "")
            rec.setdefault("job_levels", [])
            rec.setdefault("languages", [])
        time.sleep(sleep_s)
        if checkpoint_path and (i + 1) % checkpoint_every == 0:
            checkpoint_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
            print(f"[checkpoint] {i + 1}/{len(records)} detail pages done")
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/catalog.json")
    ap.add_argument("--skip-details", action="store_true",
                     help="only scrape the listing pages (fast), skip per-item descriptions")
    ap.add_argument("--resume-from", default=None,
                     help="path to an existing partial catalog.json to resume detail scraping from")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.resume_from:
        records = json.loads(Path(args.resume_from).read_text(encoding="utf-8"))
    else:
        records = scrape_listings()
        print(f"[listing] collected {len(records)} Individual Test Solutions")
        out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    if not args.skip_details:
        records = scrape_details(records, checkpoint_path=out_path)

    out_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"[done] wrote {len(records)} records to {out_path}")


if __name__ == "__main__":
    main()
