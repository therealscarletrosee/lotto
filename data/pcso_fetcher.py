"""
data/pcso_fetcher.py
--------------------
Fetch official draw results from the PCSO "Search Lotto Result" page:
    https://www.pcso.gov.ph/searchlottoresult.aspx

The page is an old ASP.NET WebForms page, so a search works like this:
  1. GET the page and read its hidden fields (__VIEWSTATE, etc.).
  2. POST those fields back together with the chosen game / start date /
     end date and the Search button.
  3. Parse the results table (GridView) from the returned HTML.
  4. If the results are paged, follow the pager links.

Dropdown values are read from the live page (matched by their visible text),
so nothing about the site's internal option codes is hard-coded.

DISCLAIMER: This only retrieves historical results. Lottery draws are random
and independent; past results do not predict future draws.
"""

import re
from datetime import date, datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd
import requests
from bs4 import BeautifulSoup

PCSO_URL = "https://www.pcso.gov.ph/searchlottoresult.aspx"

# Used only as a fallback when the live page can't be reached.
FALLBACK_GAMES = [
    "All Games",
    "Ultra Lotto 6/58",
    "Grand Lotto 6/55",
    "Superlotto 6/49",
    "Megalotto 6/45",
    "Lotto 6/42",
    "6Digit",
    "4Digit",
    "Suertres Lotto 11AM",
    "Suertres Lotto 4PM",
    "Suertres Lotto 9PM",
    "EZ2 Lotto 11AM",
    "EZ2 Lotto 4PM",
    "EZ2 Lotto 9PM",
]

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
    "Cache-Control": "max-age=0",
}

MONTHS = [
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
]


class PCSOFetchError(Exception):
    """Raised for any problem fetching or parsing PCSO results."""


# ── helpers ──────────────────────────────────────────────────────────────────
def _norm(text: str) -> str:
    """Lowercase and strip everything but letters/digits for fuzzy matching."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def _find_select(soup: BeautifulSoup, suffix: str):
    for sel in soup.find_all("select"):
        name = sel.get("name", "")
        if name.endswith(suffix):
            return sel
    return None


def _form_fields(soup: BeautifulSoup) -> Dict[str, str]:
    """Collect hidden/text inputs and the currently selected value of selects."""
    data: Dict[str, str] = {}
    for inp in soup.find_all("input"):
        name = inp.get("name")
        typ = (inp.get("type") or "text").lower()
        if not name or typ in ("submit", "button", "image", "checkbox", "radio", "file"):
            continue
        data[name] = inp.get("value", "")
    for sel in soup.find_all("select"):
        name = sel.get("name")
        if not name:
            continue
        chosen = sel.find("option", selected=True) or sel.find("option")
        data[name] = chosen.get("value", chosen.get_text(strip=True)) if chosen else ""
    data.setdefault("__EVENTTARGET", "")
    data.setdefault("__EVENTARGUMENT", "")
    return data


def _option_value(select, wanted: str) -> Optional[str]:
    """Find an <option> whose text/value matches `wanted`; return its value."""
    w = _norm(wanted)
    options = select.find_all("option")
    # exact match on text or value
    for o in options:
        if _norm(o.get_text()) == w or _norm(o.get("value", "")) == w:
            return o.get("value", o.get_text(strip=True))
    # numeric match ("05" vs "5")
    if w.isdigit():
        for o in options:
            t = _norm(o.get_text())
            if t.isdigit() and int(t) == int(w):
                return o.get("value", o.get_text(strip=True))
    # loose "contains" match (e.g. "Megalotto 6/45" vs "Mega Lotto 6/45")
    for o in options:
        t = _norm(o.get_text())
        if w and (w in t or t in w) and t:
            return o.get("value", o.get_text(strip=True))
    return None


def _set_select(fields: Dict[str, str], soup, suffix: str, wanted: str) -> None:
    sel = _find_select(soup, suffix)
    if sel is None:
        raise PCSOFetchError(
            f"Could not find the '{suffix}' dropdown on the PCSO page. "
            "The site layout may have changed."
        )
    val = _option_value(sel, wanted)
    if val is None:
        available = [o.get_text(strip=True) for o in sel.find_all("option")]
        raise PCSOFetchError(
            f"'{wanted}' is not an option in '{suffix}'. Available: {available}"
        )
    fields[sel["name"]] = val


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update(_HEADERS)
    try:  # warm-up visit so the session gets normal cookies, like a real browser
        s.get("https://www.pcso.gov.ph/", timeout=15)
    except requests.RequestException:
        pass
    s.headers["Referer"] = PCSO_URL
    return s


# ── public: dropdown options ─────────────────────────────────────────────────
def get_game_options(timeout: int = 20) -> List[str]:
    """Return the game names offered by the live PCSO dropdown."""
    resp = _session().get(PCSO_URL, timeout=timeout)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    sel = _find_select(soup, "ddlSelectGame")
    if sel is None:
        raise PCSOFetchError("Game dropdown not found on the PCSO page.")
    return [o.get_text(strip=True) for o in sel.find_all("option") if o.get_text(strip=True)]


# ── parsing ──────────────────────────────────────────────────────────────────
def _parse_date(text: str) -> Optional[date]:
    text = text.strip()
    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%B %d, %Y", "%b %d, %Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _parse_results_table(soup: BeautifulSoup) -> List[dict]:
    """Extract rows from the results grid."""
    target = None
    for table in soup.find_all("table"):
        header_text = " ".join(
            c.get_text(" ", strip=True).lower() for c in table.find_all(["th", "td"], limit=12)
        )
        if "combination" in header_text and "draw date" in header_text:
            target = table
            # prefer the innermost matching table
            inner = [t for t in table.find_all("table")
                     if "combination" in t.get_text(" ", strip=True).lower()]
            if inner:
                target = inner[-1]
            break
    if target is None:
        return []

    rows = target.find_all("tr")
    header_idx: Dict[str, int] = {}
    parsed: List[dict] = []
    for tr in rows:
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
        if not cells:
            continue
        lowered = [c.lower() for c in cells]
        if not header_idx and any("combination" in c for c in lowered):
            for i, c in enumerate(lowered):
                if "game" in c:
                    header_idx["game"] = i
                elif "combination" in c:
                    header_idx["combo"] = i
                elif "date" in c:
                    header_idx["date"] = i
                elif "jackpot" in c:
                    header_idx["jackpot"] = i
                elif "winner" in c:
                    header_idx["winners"] = i
            continue
        if not header_idx or len(cells) < len(header_idx):
            continue
        try:
            game = cells[header_idx["game"]].strip()
            combo = re.sub(r"\s+", "", cells[header_idx["combo"]])
            d = _parse_date(cells[header_idx["date"]])
        except (KeyError, IndexError):
            continue
        parts = combo.split("-")
        if d is None or not parts or not all(p.isdigit() for p in parts):
            continue  # pager row, empty row, etc.
        parsed.append({
            "game_name": game,
            "draw_date": d,
            "numbers": "-".join(parts),
            "jackpot": cells[header_idx["jackpot"]] if "jackpot" in header_idx else "",
            "winners": cells[header_idx["winners"]] if "winners" in header_idx else "",
        })
    return parsed


def _pager_links(soup: BeautifulSoup) -> List[Tuple[str, str]]:
    """Return (event_target, 'Page$N') for each pager link on the page."""
    out = []
    for a in soup.find_all("a", href=True):
        m = re.search(r"__doPostBack\('([^']+)','(Page\$\d+)'\)", a["href"])
        if m:
            out.append((m.group(1), m.group(2)))
    return out


# ── public: fetch ────────────────────────────────────────────────────────────
def fetch_results(
    game: str,
    start: date,
    end: date,
    timeout: int = 30,
    max_pages: int = 60,
) -> pd.DataFrame:
    """
    Search PCSO results for `game` between `start` and `end` (inclusive).

    Returns a DataFrame with columns:
        game_name, draw_date (date), numbers ("03-15-22-31-38-42"),
        jackpot, winners
    Raises PCSOFetchError on any failure.
    """
    if start > end:
        raise PCSOFetchError("Start date must be on or before the end date.")

    s = _session()
    try:
        first = s.get(PCSO_URL, timeout=timeout)
        first.raise_for_status()
    except requests.RequestException as e:
        raise PCSOFetchError(f"Could not reach the PCSO website: {e}") from e

    soup = BeautifulSoup(first.text, "html.parser")
    fields = _form_fields(soup)

    _set_select(fields, soup, "ddlStartMonth", MONTHS[start.month - 1])
    _set_select(fields, soup, "ddlStartDate", str(start.day))
    _set_select(fields, soup, "ddlStartYear", str(start.year))
    _set_select(fields, soup, "ddlEndMonth", MONTHS[end.month - 1])
    _set_select(fields, soup, "ddlEndDate", str(end.day))
    _set_select(fields, soup, "ddlEndYear", str(end.year))
    _set_select(fields, soup, "ddlSelectGame", game)

    btn = next(
        (i for i in soup.find_all("input", type="submit")
         if i.get("name", "").endswith("btnSearch")),
        None,
    )
    if btn is None:
        raise PCSOFetchError("Search button not found on the PCSO page.")
    fields[btn["name"]] = btn.get("value", "Search")

    try:
        resp = s.post(PCSO_URL, data=fields, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException as e:
        raise PCSOFetchError(f"PCSO search request failed: {e}") from e

    all_rows: List[dict] = []
    seen_pages = {1}
    current_page = 1
    for _ in range(max_pages):
        page_soup = BeautifulSoup(resp.text, "html.parser")
        all_rows.extend(_parse_results_table(page_soup))

        # follow the next pager link, if any
        links = _pager_links(page_soup)
        next_links = sorted(
            ((int(arg.split("$")[1]), tgt, arg) for tgt, arg in links
             if int(arg.split("$")[1]) not in seen_pages),
        )
        next_links = [n for n in next_links if n[0] > current_page]
        if not next_links:
            break
        num, target, arg = next_links[0]
        post_fields = _form_fields(page_soup)
        # keep the same search criteria
        for k in list(fields):
            if k.endswith(("ddlStartMonth", "ddlStartDate", "ddlStartYear",
                           "ddlEndMonth", "ddlEndDate", "ddlEndYear", "ddlSelectGame")):
                post_fields[k] = fields[k]
        post_fields["__EVENTTARGET"] = target
        post_fields["__EVENTARGUMENT"] = arg
        try:
            resp = s.post(PCSO_URL, data=post_fields, timeout=timeout)
            resp.raise_for_status()
        except requests.RequestException as e:
            raise PCSOFetchError(f"Failed while loading page {num}: {e}") from e
        seen_pages.add(num)
        current_page = num

    if not all_rows:
        return pd.DataFrame(columns=["game_name", "draw_date", "numbers", "jackpot", "winners"])

    df = pd.DataFrame(all_rows).drop_duplicates(subset=["game_name", "draw_date", "numbers"])
    df = df.sort_values("draw_date").reset_index(drop=True)
    return df


# ── fallback: parse results copied from the PCSO page in a browser ──────────
_COMBO_RE = re.compile(r"\b\d{1,2}(?:\s*-\s*\d{1,2})+\b")
_DATE_RE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b")


def parse_pasted_results(text: str, default_game: str = "") -> pd.DataFrame:
    """
    Parse rows copied from the PCSO results table (tab- or space-separated).
    Each row needs a combination like 37-35-44-47-43-14 and a date like 5/3/2026.
    The game name is whatever text precedes the combination (or default_game).
    """
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        combo_m = _COMBO_RE.search(line)
        date_m = _DATE_RE.search(line)
        if not combo_m or not date_m:
            continue  # header row, blank, etc.
        d = _parse_date(date_m.group(0))
        if d is None:
            continue
        game = line[: combo_m.start()].strip(" \t,|") or default_game
        rest = line[date_m.end():].strip().split()
        rows.append({
            "game_name": game,
            "draw_date": d,
            "numbers": re.sub(r"\s+", "", combo_m.group(0)),
            "jackpot": rest[0] if rest else "",
            "winners": rest[1] if len(rest) > 1 else "",
        })
    cols = ["game_name", "draw_date", "numbers", "jackpot", "winners"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows).drop_duplicates(subset=["game_name", "draw_date", "numbers"])
    return df.sort_values("draw_date").reset_index(drop=True)
