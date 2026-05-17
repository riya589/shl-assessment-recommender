"""
scraper.py — Scrapes the SHL product catalog (Individual Test Solutions only).
Saves results to catalog.json.

SHL catalog URL pattern: ?start=0, ?start=12, ?start=24, ...
The page has two sections:
  1. Pre-packaged Job Solutions  (SKIP)
  2. Individual Test Solutions   (KEEP)
"""

import json
import logging
import time
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

BASE_URL = "https://www.shl.com"
CATALOG_URL = f"{BASE_URL}/solutions/products/product-catalog/"
OUTPUT_FILE = "catalog.json"
DELAY = 1  # seconds between requests
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

# SHL catalog uses start= pagination in steps of 12
PAGE_SIZE = 12


def check_robots() -> bool:
    """Check robots.txt. Returns True if allowed."""
    rp = RobotFileParser()
    rp.set_url(f"{BASE_URL}/robots.txt")
    try:
        rp.read()
        allowed = rp.can_fetch("*", CATALOG_URL)
        if not allowed:
            logger.warning("robots.txt disallows scraping %s", CATALOG_URL)
        else:
            logger.info("robots.txt allows scraping.")
        return allowed
    except Exception as e:
        logger.warning("Could not read robots.txt: %s", e)
        return True  # proceed if we can't check


def get_page(url: str) -> BeautifulSoup | None:
    """Fetch a page and return BeautifulSoup, or None on error."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=20)
        resp.raise_for_status()
        return BeautifulSoup(resp.text, "html.parser")
    except Exception as e:
        logger.warning("Could not fetch %s: %s", url, e)
        return None


def parse_bool_icon(cell) -> bool:
    """Return True if a table cell contains a tick/yes indicator."""
    # Check for <img> with tick-like alt/src
    for img in cell.find_all("img"):
        src = (img.get("src") or "").lower()
        alt = (img.get("alt") or "").lower()
        if any(k in src + alt for k in ("check", "tick", "yes", "true", "circle")):
            return True

    # Check for <span> with class like "catalogue__circle" or similar
    for span in cell.find_all("span"):
        cls = " ".join(span.get("class", [])).lower()
        if any(k in cls for k in ("yes", "check", "tick", "circle", "true", "green")):
            return True

    # Check raw text
    text = cell.get_text(strip=True).lower()
    return text in ("yes", "true", "✓", "✔", "●")


def _parse_individual_tests_table(table) -> list[dict]:
    """
    Parse one page-worth of rows from the Individual Test Solutions table.
    Returns a list of dicts (without descriptions — those are fetched separately).
    """
    items = []
    rows = table.find_all("tr")

    # Detect column positions from header row
    header_row = None
    for row in rows:
        if row.find("th"):
            header_row = row
            break

    col_name = 0
    col_remote = -2  # second to last
    col_adaptive = -1  # last
    col_type_start = 1
    col_type_end = -2  # exclusive

    if header_row:
        headers = [th.get_text(strip=True).lower() for th in header_row.find_all("th")]
        logger.debug("Column headers: %s", headers)
        for i, h in enumerate(headers):
            if "remote" in h:
                col_remote = i
            elif "adaptive" in h or "irt" in h:
                col_adaptive = i

    for row in rows:
        if row.find("th"):
            continue  # skip header rows
        cells = row.find_all("td")
        if len(cells) < 3:
            continue

        # Name + link
        name_cell = cells[0]
        a_tag = name_cell.find("a")
        if not a_tag:
            continue

        name = a_tag.get_text(strip=True)
        href = a_tag.get("href", "")
        if href.startswith("/"):
            product_url = BASE_URL + href
        elif href.startswith("http"):
            product_url = href
        else:
            product_url = BASE_URL + "/" + href.lstrip("/")

        # Remote testing & adaptive support (last two columns)
        n = len(cells)
        adaptive_support = parse_bool_icon(cells[col_adaptive if col_adaptive >= 0 else n + col_adaptive])
        remote_testing = parse_bool_icon(cells[col_remote if col_remote >= 0 else n + col_remote])

        # Test type: concatenate all middle column values that look like type codes
        type_cells = cells[col_type_start: (col_type_end if col_type_end >= 0 else n + col_type_end)]
        type_codes = []
        for tc in type_cells:
            t = tc.get_text(strip=True)
            if t and len(t) <= 3:
                type_codes.append(t)
        test_type = ", ".join(type_codes)

        items.append({
            "name": name,
            "url": product_url,
            "test_type": test_type,
            "description": "",          # filled in later
            "remote_testing": remote_testing,
            "adaptive_support": adaptive_support,
            "duration_minutes": None,
        })

    return items


def scrape_catalog_page(start: int) -> tuple[list[dict], bool]:
    """
    Fetch one page of the catalog (Individual Test Solutions section only).
    Returns (items, has_more).
    """
    url = f"{CATALOG_URL}?start={start}" if start > 0 else CATALOG_URL
    logger.info("Fetching page (start=%d): %s", start, url)
    soup = get_page(url)
    if soup is None:
        return [], False

    # -----------------------------------------------------------------------
    # Find the "Individual Test Solutions" section.
    # SHL renders two tables on one page.  We need the second one.
    # Strategy: find a heading containing "individual" then take the next table.
    # -----------------------------------------------------------------------
    individual_table = None

    # Look for a heading that says "Individual Test Solutions"
    headings = soup.find_all(["h2", "h3", "h4", "h5", "div"],
                             string=lambda t: t and "individual" in t.lower())
    if not headings:
        # Try broader search — the heading might wrap other tags
        for tag in soup.find_all(["h2", "h3", "h4", "h5", "div"]):
            if "individual" in tag.get_text(strip=True).lower():
                headings = [tag]
                break

    if headings:
        # The Individual Test Solutions table comes after this heading
        heading_el = headings[0]
        table = heading_el.find_next("table")
        if table:
            individual_table = table
            logger.debug("Found Individual Test Solutions table after heading.")

    # Fallback: if two tables exist, take the second one (first = Pre-packaged)
    if individual_table is None:
        tables = soup.find_all("table")
        if len(tables) >= 2:
            individual_table = tables[1]
            logger.info("No heading found; using table[1] as Individual Test Solutions.")
        elif len(tables) == 1:
            individual_table = tables[0]
            logger.warning("Only one table found — using it (may include Job Solutions).")

    if individual_table is None:
        logger.warning("No table found on page (start=%d).", start)
        return [], False

    items = _parse_individual_tests_table(individual_table)
    logger.info("  Found %d items on this page.", len(items))

    # Determine if there's a next page by checking the pagination controls
    # SHL uses "Next" button or the count of items (< PAGE_SIZE means last page)
    has_next_button = bool(
        soup.find("a", string=lambda t: t and "next" in t.lower()) or
        soup.find("li", class_=lambda c: c and "next" in (c or "").lower()) or
        soup.find("a", attrs={"aria-label": lambda v: v and "next" in v.lower()})
    )

    has_more = has_next_button or len(items) >= PAGE_SIZE
    return items, has_more


def fetch_description(url: str) -> str:
    """Fetch description from an individual product page."""
    try:
        soup = get_page(url)
        time.sleep(DELAY)
        if soup is None:
            return ""
        # 1. Meta description
        meta = soup.find("meta", attrs={"name": "description"})
        if meta and meta.get("content"):
            return meta["content"].strip()
        # 2. OG description
        og = soup.find("meta", property="og:description")
        if og and og.get("content"):
            return og["content"].strip()
        # 3. First <p> in main content
        main = soup.find("main") or soup.find("article") or soup
        p = main.find("p")
        if p:
            return p.get_text(strip=True)[:500]
        return ""
    except Exception as e:
        logger.warning("Could not fetch description from %s: %s", url, e)
        return ""


def scrape_all() -> list[dict]:
    """Scrape all pages and return combined Individual Test Solutions list."""
    check_robots()
    all_items: list[dict] = []
    start = 0
    seen_names: set[str] = set()

    while True:
        items, has_more = scrape_catalog_page(start)

        for item in items:
            if item["name"] not in seen_names:
                seen_names.add(item["name"])
                all_items.append(item)

        if not has_more or not items:
            break

        start += PAGE_SIZE
        time.sleep(DELAY)

    logger.info("Total unique items scraped: %d", len(all_items))

    # Fetch descriptions (one per item, with delay)
    logger.info("Fetching product page descriptions...")
    for i, item in enumerate(all_items):
        logger.info("  [%d/%d] %s", i + 1, len(all_items), item["name"])
        item["description"] = fetch_description(item["url"])
        time.sleep(DELAY)

    return all_items


def main():
    logger.info("Starting SHL catalog scrape...")
    items = scrape_all()
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)
    logger.info("Done. Saved %d items to %s.", len(items), OUTPUT_FILE)


if __name__ == "__main__":
    main()
