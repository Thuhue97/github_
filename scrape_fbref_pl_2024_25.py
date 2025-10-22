#!/usr/bin/env python3
import argparse
import sys
import time
from typing import Dict, List, Tuple
import requests
import pandas as pd
from bs4 import BeautifulSoup
import sqlite3

BASE = "https://fbref.com"
PL_2024_25 = f"{BASE}/en/comps/9/2024-2025/2024-2025-Premier-League-Stats"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/127.0.0.0 Safari/537.36",
}

SESSION = requests.Session()
SESSION.headers.update(HEADERS)

# Some FBref tables are in HTML comments. This helper extracts them.
def _parse_html_with_comments(html: str) -> BeautifulSoup:
    soup = BeautifulSoup(html, "lxml")
    comments = soup.find_all(string=lambda text: isinstance(text, (BeautifulSoup.Comment if hasattr(BeautifulSoup, 'Comment') else type(None))))
    # Fallback: bs4 stores comments as type Comment in bs4.element
    from bs4 import Comment
    for c in soup.find_all(string=lambda t: isinstance(t, Comment)):
        try:
            frag = BeautifulSoup(c, "lxml")
            for el in frag.contents:
                soup.append(el)
        except Exception:
            continue
    return soup


def get_pl_teams() -> List[Tuple[str, str]]:
    """Return list of (team_name, team_url) for PL 2024-25."""
    resp = SESSION.get(PL_2024_25, timeout=30)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")
    # Teams appear in a table with id="standings" or similar; robustly collect team links pointing to /en/squads/
    teams: List[Tuple[str, str]] = []
    for a in soup.select("a[href*='/en/squads/']"):
        name = a.get_text(strip=True)
        href = a.get("href")
        if not href:
            continue
        # Ensure season path has 2024-2025 in it OR accept squad base link, we'll construct season later
        if "/en/squads/" in href:
            # Normalize to absolute
            url = href if href.startswith("http") else f"{BASE}{href}"
            # dedupe by slug
            teams.append((name, url))
    # Deduplicate by squad id (the 8-char token)
    seen = set()
    unique: List[Tuple[str, str]] = []
    for name, url in teams:
        parts = url.split("/en/squads/")
        if len(parts) < 2:
            continue
        rest = parts[1]
        squad_id = rest.split("/")[0]
        if squad_id and squad_id not in seen:
            seen.add(squad_id)
            # Build the season squad page if not present
            if "/2024-2025/" not in url:
                url = f"{BASE}/en/squads/{squad_id}/2024-2025"
            unique.append((name, url))
    return unique


def read_table(table) -> pd.DataFrame:
    """Convert an FBref HTML table to DataFrame, keeping header rows with multi-index flattened."""
    # Use pandas read_html on the table's outer HTML
    try:
        df_list = pd.read_html(str(table))
        if not df_list:
            return pd.DataFrame()
        df = df_list[0]
    except Exception:
        return pd.DataFrame()
    # Drop rows of summary or header repeats
    # FBref often includes columns like 'Rk'; drop it
    if "Rk" in df.columns:
        df = df[df["Rk"].astype(str).str.isnumeric()].copy()
        df = df.drop(columns=["Rk"])  # keep only player rows
    # Normalize column names: flatten multiindex, strip
    df.columns = [" ".join([str(x) for x in (col if isinstance(col, tuple) else (col,)) if str(x) != "nan"]).strip() for col in df.columns]
    # Standardize 'Player' and 'Nation', 'Pos', 'Squad', 'Comp', 'Age', 'Born' present in standard table
    # Ensure 'Player' is string
    if "Player" in df.columns:
        df["Player"] = df["Player"].astype(str)
    # Extract player URL if present in the original table
    links = []
    for tr in BeautifulSoup(str(table), "lxml").select("tbody tr"):
        a = tr.select_one("th[data-stat='player'] a")
        links.append(a.get("href") if a else None)
    if links and "Player" in df.columns and len(links) == len(df):
        df["player_href"] = links
    return df


STAT_TABLE_IDS = [
    # Core tables present on squad season page
    "stats_standard_",  # Standard Stats (includes Minutes, Goals, Assists)
    "stats_shooting_",  # Shooting
    "stats_passing_",   # Passing
    "stats_passing_types_",  # Passing Types
    "stats_gca_",       # Goal and Shot Creation
    "stats_defense_",   # Defensive Actions
    "stats_possession_",# Possession
    "stats_playing_time_", # Playing Time (has Minutes)
    "stats_misc_",      # Miscellaneous
    "keepers_",         # Goalkeeping
    "keepers_adv_",     # Advanced Goalkeeping
]


def get_team_player_tables(team_season_url: str) -> Dict[str, pd.DataFrame]:
    """Fetch team season page and return mapping of table_name -> DataFrame for all player stat tables."""
    resp = SESSION.get(team_season_url, timeout=30)
    resp.raise_for_status()
    html = resp.text
    # FBref often comments out tables; parse comments into DOM as well
    soup = BeautifulSoup(html, "lxml")
    from bs4 import Comment
    for c in soup.find_all(string=lambda t: isinstance(t, Comment)):
        try:
            frag = BeautifulSoup(c, "lxml")
            for el in frag.contents:
                soup.append(el)
        except Exception:
            continue

    tables: Dict[str, pd.DataFrame] = {}
    for tid in STAT_TABLE_IDS:
        # Some tables id pattern include team id suffix; find by prefix
        for table in soup.select(f"table[id^='{tid}']"):
            name = table.get("id") or tid
            df = read_table(table)
            if not df.empty:
                tables[name] = df
    return tables


def merge_player_stat_tables(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Merge per-player rows across all tables on Player and player_href keys."""
    base_df = None
    # Choose a base that has 'Player' and minutes if possible
    # Try 'stats_playing_time' or 'stats_standard'
    candidates = [k for k in tables.keys() if k.startswith("stats_playing_time_")]
    if not candidates:
        candidates = [k for k in tables.keys() if k.startswith("stats_standard_")]
    if candidates:
        base_df = tables[candidates[0]].copy()
    else:
        # fallback to any
        for _, df in tables.items():
            base_df = df.copy()
            break
    if base_df is None or base_df.empty:
        return pd.DataFrame()

    # Ensure merge keys
    if "player_href" not in base_df.columns and any("player_href" in t.columns for t in tables.values()):
        # best effort: add empty hrefs
        base_df["player_href"] = None

    # Start with base and outer-merge others
    merged = base_df
    for name, df in tables.items():
        if df is base_df:
            continue
        # Reduce duplicate columns if same names present
        # Ensure df has merge keys
        if "Player" not in df.columns:
            continue
        if "player_href" not in df.columns and "player_href" in merged.columns:
            df = df.copy()
            df["player_href"] = None
        on_cols = [c for c in ["player_href", "Player"] if c in merged.columns and c in df.columns]
        if not on_cols:
            continue
        merged = pd.merge(merged, df, on=on_cols, how="outer", suffixes=("", f"__{name}"))
    # Drop duplicate team-level rows like 'Squad Total' or 'Opponent'
    merged = merged[merged["Player"].str.lower() != "squad total"]
    merged = merged[merged["Player"].str.lower() != "opponent"]

    # Deduplicate columns: If columns are duplicated due to merges, keep first occurrence
    merged = merged.loc[:, ~merged.columns.duplicated()]
    return merged


def parse_minutes_column(df: pd.DataFrame) -> pd.Series:
    """Best-effort extract minutes played across possible minute columns."""
    minute_cols = [
        "Min",
        "Minutes",
        "Playing Time Min",
        "90s",  # number of 90s, can multiply later if needed
        "Min_Playing Time",
        "MP",
    ]
    available = [c for c in minute_cols if c in df.columns]
    if not available:
        # try flexible match
        available = [c for c in df.columns if c.lower() in ("min", "minutes") or c.endswith(" Min")]
    minutes = pd.to_numeric(df[available[0]], errors="coerce") if available else pd.Series([None]*len(df))
    # If only 90s available, convert to minutes
    if available and available[0] == "90s":
        minutes = (minutes * 90.0)
    return minutes


def clean_and_fill(df: pd.DataFrame) -> pd.DataFrame:
    # Replace NaN/None with 'N/a' as strings
    df = df.copy()
    df = df.where(pd.notnull(df), None)
    # Convert all to string, fill None with 'N/a'
    def to_str(x):
        if x is None:
            return "N/a"
        return str(x)
    for col in df.columns:
        df[col] = df[col].map(to_str)
    return df


def scrape_premier_league(min_minutes: int = 90, sleep: float = 0.5) -> pd.DataFrame:
    teams = get_pl_teams()
    all_rows = []
    for team_name, team_url in teams:
        # Ensure we are on the team season page with squad
        if not team_url.endswith("/2024-2025"):
            team_url = team_url.rstrip("/") + "/2024-2025"
        # The squad page URL has trailing Team-Stats path, but base has team
        # Append team stats page path if not present
        # Often squad stats live at `${team_url}/matchlogs/all_comps/matchlogs` or under team season root; rely on tables found
        try:
            tables = get_team_player_tables(team_url)
        except Exception as e:
            print(f"Warning: failed fetching {team_url}: {e}", file=sys.stderr)
            continue
        if not tables:
            continue
        merged = merge_player_stat_tables(tables)
        if merged.empty:
            continue
        minutes = parse_minutes_column(merged)
        merged["__Minutes__"] = minutes
        filtered = merged[merged["__Minutes__"].fillna(0) > min_minutes]
        if filtered.empty:
            continue
        filtered.insert(0, "Team", team_name)
        all_rows.append(filtered.drop(columns=["__Minutes__"]))
        time.sleep(sleep)
    if not all_rows:
        return pd.DataFrame()
    result = pd.concat(all_rows, ignore_index=True)
    # Clean and fill missing values with 'N/a'
    result = clean_and_fill(result)
    return result


def persist_to_sqlite(df: pd.DataFrame, sqlite_path: str, table_name: str):
    conn = sqlite3.connect(sqlite_path)
    try:
        # All columns become TEXT to preserve 'N/a'
        # Create table with dynamic columns
        cols = df.columns.tolist()
        col_defs = ", ".join([f"[{c}] TEXT" for c in cols])
        with conn:
            conn.execute(f"CREATE TABLE IF NOT EXISTS {table_name} ({col_defs})")
            # Remove existing data to avoid duplicates on rerun
            conn.execute(f"DELETE FROM {table_name}")
        # Insert using to_sql with if_exists='append'
        df.to_sql(table_name, conn, if_exists='append', index=False)
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description="Scrape FBref Premier League 2024-2025 player stats (>90 minutes) to SQLite")
    parser.add_argument("--sqlite", default="pl_2024_25_stats.sqlite", help="Path to SQLite database file")
    parser.add_argument("--table", default="player_stats", help="Destination table name")
    parser.add_argument("--min-minutes", type=int, default=90, help="Minimum minutes filter (strictly greater than)")
    parser.add_argument("--sleep", type=float, default=0.5, help="Sleep seconds between teams to be polite")
    args = parser.parse_args()

    df = scrape_premier_league(min_minutes=args.min_minutes, sleep=args.sleep)
    if df.empty:
        print("No data scraped. The site structure may have changed or network blocked.")
        sys.exit(1)
    persist_to_sqlite(df, args.sqlite, args.table)
    print(f"Wrote {len(df)} rows to {args.sqlite}:{args.table}")


if __name__ == "__main__":
    main()
