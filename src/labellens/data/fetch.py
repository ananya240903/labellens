"""M1 step 1: remote DuckDB query -> local parquet.

Two stages, so the slow network part happens exactly once:

  1. cache   Read ONLY the needed columns of the remote 6.4 GB parquet (about
             0.6 GB of it) and save them locally, all rows, unchanged.
  2. filter  From that local cache keep rows with a valid NOVA group, a valid
             Nutri-Score grade and English ingredient text.

Stage 1 is skipped when the cache file already exists (use --refresh to redo it).
schema.py runs its row counts against the same cache.

Run:  python -m labellens.data.fetch               (full; network-bound)
      python -m labellens.data.fetch --limit 50000 (smoke: first N source rows)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import duckdb

from labellens.utils import REPO_ROOT, load_config, write_result

# The only columns ever read from the remote file.
COLUMNS = [
    "code", "lang", "ingredients_text", "product_name", "nova_group",
    "nutriscore_grade", "additives_tags", "countries_tags", "brands",
    "brands_tags", "categories_tags", "labels_tags",
]


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    # Keep DuckDB within a laptop's RAM; it spills to disk beyond this.
    # Row order does not matter here, and not preserving it lowers memory use.
    con.execute("SET memory_limit = '4GB'")
    con.execute("SET preserve_insertion_order = false")
    # The remote read is thousands of small HTTP range requests, so the time is
    # spent waiting on the network, not on the CPU. More threads = more requests
    # in flight at once.
    con.execute("SET threads = 16")
    return con


def cache_path(cfg: dict, limit: int | None) -> Path:
    path = REPO_ROOT / cfg["paths"]["cache"]
    # A smoke run gets its own file so it can never replace the full cache.
    return path.with_name(path.stem + "_smoke.parquet") if limit else path


def cache_columns(con, url: str, out: Path, limit: int | None) -> None:
    """Stage 1: column projection over HTTP. No row filter, no transformation."""
    limit_sql = f"LIMIT {int(limit)}" if limit else ""
    cols = ", ".join(COLUMNS)
    con.execute(
        f"COPY (SELECT {cols} FROM read_parquet('{url}') {limit_sql}) "
        f"TO '{out.as_posix()}' (FORMAT parquet, COMPRESSION zstd)"
    )


def build_filter_query(source: Path, cfg: dict) -> str:
    """Stage 2 SQL, run on the local cache."""
    grades = ", ".join(f"'{g}'" for g in cfg["filters"]["valid_nutriscore"])
    novas = ", ".join(str(n) for n in cfg["filters"]["valid_nova"])
    india = cfg["filters"]["india_tag"]

    # ingredients_text is a list of {lang, text} structs. We keep two strings:
    #   ingredients_text_en   - the entry whose lang is 'en'
    #   ingredients_text_main - the 'main' entry (text in the product's main
    #                           language, given by the `lang` column)
    # clean.py decides which one to use.
    return f"""
    WITH src AS (
        SELECT
            code,
            lang,
            list_filter(ingredients_text, lambda x: x.lang = 'en')[1].text   AS ingredients_text_en,
            list_filter(ingredients_text, lambda x: x.lang = 'main')[1].text AS ingredients_text_main,
            list_filter(product_name, lambda x: x.lang = 'main')[1].text     AS product_name,
            nova_group,
            nutriscore_grade,
            additives_tags,
            countries_tags,
            brands,
            brands_tags,
            categories_tags,
            labels_tags
        FROM read_parquet('{source.as_posix()}')
        WHERE nova_group IN ({novas})
          AND nutriscore_grade IN ({grades})
    )
    SELECT *, coalesce(list_contains(countries_tags, '{india}'), false) AS is_india
    FROM src
    WHERE length(trim(coalesce(ingredients_text_en, ''))) > 0
       OR (lang = 'en' AND length(trim(coalesce(ingredients_text_main, ''))) > 0)
    """


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, default=None, help="only read the first N source rows")
    parser.add_argument("--refresh", action="store_true", help="re-download the column cache")
    parser.add_argument("--out", type=str, default=None, help="output parquet path")
    args = parser.parse_args()

    cfg = load_config("data.yaml")
    cache = cache_path(cfg, args.limit)
    out = Path(args.out) if args.out else REPO_ROOT / cfg["paths"]["raw"]
    if args.limit and not args.out:
        out = out.with_name(out.stem + "_smoke.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)

    con = connect()
    cache_seconds = None
    if args.refresh or not cache.exists():
        print(f"Stage 1: caching {len(COLUMNS)} columns to {cache} ...")
        start = time.time()
        # Write to a temp name first so an interrupted download is never
        # mistaken for a complete cache.
        tmp = cache.with_suffix(".partial")
        cache_columns(con, cfg["source"]["parquet_url"], tmp, args.limit)
        tmp.replace(cache)
        cache_seconds = round(time.time() - start, 1)
        print(f"  done in {cache_seconds}s, {round(cache.stat().st_size / 1e6, 1)} MB")
    else:
        print(f"Stage 1: using existing cache {cache}")

    print(f"Stage 2: filtering to {out} ...")
    con.execute(
        f"COPY ({build_filter_query(cache, cfg)}) TO '{out.as_posix()}' (FORMAT parquet, COMPRESSION zstd)"
    )
    source_rows = con.execute(f"SELECT count(*) FROM read_parquet('{cache.as_posix()}')").fetchone()[0]
    n_rows, n_india = con.execute(
        f"SELECT count(*), count_if(is_india) FROM read_parquet('{out.as_posix()}')"
    ).fetchone()
    print(f"  {n_rows:,} of {source_rows:,} rows kept ({n_india:,} India)")

    write_result(
        "fetch.json" if not args.limit else "fetch_smoke.json",
        {
            "limit": args.limit,
            "columns_read": COLUMNS,
            "source_rows": source_rows,
            "rows_kept": n_rows,
            "india_rows_kept": n_india,
            "cache_mb": round(cache.stat().st_size / 1e6, 1),
            "filtered_mb": round(out.stat().st_size / 1e6, 1),
            "cache_download_seconds": cache_seconds,
        },
        config=cfg,
    )


if __name__ == "__main__":
    main()
