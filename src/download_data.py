"""STEP 1a - Download the most recent Chicago crime records (600,000 = 500K + 100K extension).

Uses the Chicago Data Portal SODA API (dataset ijzp-q8t2, "Crimes - 2001 to Present") with the
query from the project brief (all 22 columns, ORDER BY date DESC). The API returns at most
50,000 rows per request, so the query is paged. `id` is added as a tie-breaker so the order is
deterministic when many crimes share the same timestamp.

Paging uses *keyset pagination*: each page asks for rows strictly older than the last row already
saved (date < last_date, or same date and id < last_id). Unlike OFFSET paging this never skips or
repeats rows when the portal publishes new crimes between requests - which is what makes it safe to
EXTEND an existing download later.

Run:
  python -m src.download_data                 # fresh download of SAMPLE_SIZE rows
  python -m src.download_data --more 100000   # append the next 100,000 older rows to the existing file
"""
from __future__ import annotations

import argparse
import csv
import io
import time
import urllib.parse
import urllib.request

from src.config import DATASET_URL, RAW_COLUMNS, RAW_CSV, SAMPLE_SIZE, ensure_dirs

PAGE_SIZE = 50_000


def build_url(limit: int, after: tuple[str, int] | None) -> str:
    where = ""
    if after:
        date, id_ = after
        where = f"WHERE `date` < '{date}' OR (`date` = '{date}' AND `id` < {id_}) "
    query = (
        f"SELECT {', '.join('`' + c + '`' for c in RAW_COLUMNS)} {where}"
        f"ORDER BY `date` DESC NULL FIRST, `id` DESC LIMIT {limit}"
    )
    return f"{DATASET_URL}?{urllib.parse.urlencode({'$query': query})}"


def fetch(url: str, retries: int = 4) -> str:
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PatrolIQ-student-project"})
            with urllib.request.urlopen(req, timeout=300) as resp:
                return resp.read().decode("utf-8")
        except Exception as exc:  # network hiccups / 5xx: back off and retry
            if attempt == retries:
                raise
            wait = 5 * attempt
            print(f"   request failed ({exc}); retrying in {wait}s ...")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def _last_key(path) -> tuple[str, int]:
    """(date, id) of the oldest row in an existing download = its last line."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        last = None
        for last in reader:
            pass
    row = dict(zip(header, last))
    return row["date"].replace(".000", ""), int(row["id"])


def _download_pages(writer, total: int, after: tuple[str, int] | None) -> int:
    written = 0
    while written < total:
        limit = min(PAGE_SIZE, total - written)
        t0 = time.time()
        reader = csv.reader(io.StringIO(fetch(build_url(limit, after))))
        header = next(reader)
        idx = [header.index(c) for c in RAW_COLUMNS]
        rows = [[r[i] for i in idx] for r in reader if r]
        if not rows:
            break
        writer.writerows(rows)
        written += len(rows)
        after = (rows[-1][RAW_COLUMNS.index("date")].replace(".000", ""), int(rows[-1][0]))
        print(f"   page: {len(rows):>6,} rows in {time.time() - t0:5.1f}s (total {written:,}, "
              f"oldest {after[0]})", flush=True)
        if len(rows) < limit:
            break
    return written


def download(total: int = SAMPLE_SIZE) -> None:
    """Fresh download of the `total` most recent records."""
    ensure_dirs()
    tmp = RAW_CSV.with_suffix(".part")
    with open(tmp, "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(RAW_COLUMNS)
        n = _download_pages(writer, total, after=None)
    tmp.replace(RAW_CSV)
    print(f"Saved {n:,} rows -> {RAW_CSV}")


def extend(more: int) -> None:
    """Append the next `more` older records to the existing download."""
    after = _last_key(RAW_CSV)
    print(f"Extending {RAW_CSV.name}: fetching {more:,} rows older than {after[0]} (id {after[1]})")
    tmp = RAW_CSV.with_suffix(".more.part")
    with open(tmp, "w", newline="", encoding="utf-8") as out:
        n = _download_pages(csv.writer(out), more, after)
    with open(RAW_CSV, "ab") as dst, open(tmp, "rb") as src:  # append only once the whole batch arrived
        dst.write(src.read())
    tmp.unlink()
    print(f"Appended {n:,} rows -> {RAW_CSV}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("total", nargs="?", type=int, default=SAMPLE_SIZE, help="rows for a fresh download")
    ap.add_argument("--more", type=int, help="append this many older rows to the existing file")
    args = ap.parse_args()
    extend(args.more) if args.more else download(args.total)
