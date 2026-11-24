"""M0: inspect the remote Open Food Facts parquet before writing any other code.

Answers the open questions in HANDOFF.md:
  1. real column names/types, and how ingredient text is stored
  2. how many products pass the filters, overall and for India
  3. which Nutri-Score values exist (placeholders to exclude)

Run:  python -m labellens.data.schema            (full file, a few minutes)
      python -m labellens.data.schema --limit 20000   (smoke test)

DuckDB reads the parquet over HTTP and only fetches the columns a query names,
so we never download the 6.4 GB file.
"""

from __future__ import annotations

import argparse

import duckdb

from labellens.utils import REPO_ROOT, load_config, write_result

# Columns the rest of the pipeline plans to use. schema.py checks they exist.
NEEDED_COLUMNS = [
    "code",
    "ingredients_text",
    "nova_group",
    "nutriscore_grade",
    "additives_tags",
    "countries_tags",
    "brands",
    "brands_tags",
    "categories_tags",
    "labels_tags",
    "lang",
    "product_name",
]


def source_sql(url: str, limit: int | None) -> str:
    """SQL for the source table; --limit keeps smoke runs small."""
    # Name the columns explicitly so only they are ever read over the network.
    base = f"SELECT {', '.join(NEEDED_COLUMNS)} FROM read_parquet('{url}')"
    return f"({base} LIMIT {int(limit)})" if limit else f"({base})"


def describe_columns(con: duckdb.DuckDBPyConnection, url: str) -> dict[str, str]:
    rows = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{url}')").fetchall()
    return {name: dtype for name, dtype, *_ in rows}


def count_rows(con, src: str, cfg: dict) -> dict:
    """One scan that counts every filter combination we care about."""
    grades = ", ".join(f"'{g}'" for g in cfg["filters"]["valid_nutriscore"])
    novas = ", ".join(str(n) for n in cfg["filters"]["valid_nova"])
    india = cfg["filters"]["india_tag"]

    # ingredients_text is a list of {lang, text} structs, one per language.
    # "has_en" = there is a non-empty entry whose lang is 'en'.
    sql = f"""
    WITH base AS (
        SELECT
            len(list_filter(ingredients_text,
                lambda x: x.text IS NOT NULL AND length(trim(x.text)) > 0)) > 0 AS has_any,
            len(list_filter(ingredients_text,
                lambda x: x.lang = 'en' AND x.text IS NOT NULL AND length(trim(x.text)) > 0)) > 0 AS has_en,
            nova_group IN ({novas}) AS has_nova,
            nutriscore_grade IN ({grades}) AS has_ns,
            list_contains(countries_tags, '{india}') AS is_india
        FROM {src}
    )
    SELECT
        count(*)                                                        AS total,
        count_if(has_any)                                               AS any_ingredients,
        count_if(has_en)                                                AS en_ingredients,
        count_if(has_nova)                                              AS valid_nova,
        count_if(has_ns)                                                AS valid_nutriscore,
        count_if(has_any AND has_nova AND has_ns)                       AS all_three_any_lang,
        count_if(has_en  AND has_nova AND has_ns)                       AS all_three_en,
        count_if(is_india)                                              AS india_total,
        count_if(is_india AND has_any)                                  AS india_any_ingredients,
        count_if(is_india AND has_en)                                   AS india_en_ingredients,
        count_if(is_india AND has_any AND has_nova)                     AS india_ingredients_nova,
        count_if(is_india AND has_any AND has_nova AND has_ns)          AS india_all_three_any_lang,
        count_if(is_india AND has_en  AND has_nova AND has_ns)          AS india_all_three_en
    FROM base
    """
    cur = con.execute(sql)
    names = [d[0] for d in cur.description]
    return dict(zip(names, cur.fetchone()))


def value_counts(con, src: str, expr: str, top: int = 20) -> dict:
    sql = f"SELECT {expr} AS v, count(*) AS n FROM {src} GROUP BY v ORDER BY n DESC LIMIT {top}"
    return {str(v): n for v, n in con.execute(sql).fetchall()}


def ingredient_lang_counts(con, src: str, top: int = 15) -> dict:
    """Which 'lang' keys appear inside ingredients_text (e.g. 'main', 'en', 'fr')."""
    sql = f"""
    SELECT x.lang AS lang, count(*) AS n
    FROM (SELECT unnest(ingredients_text) AS x FROM {src})
    WHERE x.text IS NOT NULL AND length(trim(x.text)) > 0
    GROUP BY lang ORDER BY n DESC LIMIT {top}
    """
    return {str(v): n for v, n in con.execute(sql).fetchall()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, default=None, help="only scan the first N rows")
    args = parser.parse_args()

    cfg = load_config("data.yaml")
    url = cfg["source"]["parquet_url"]
    # Count from the local column cache when fetch.py has built it (fast, and
    # the same rows); otherwise count over the network.
    cache = REPO_ROOT / cfg["paths"]["cache"]
    counted_from = cache.as_posix() if cache.exists() and not args.limit else url
    src = source_sql(counted_from, args.limit)
    print(f"Counting from: {counted_from}")
    con = duckdb.connect()

    print("Describing remote parquet ...")
    columns = describe_columns(con, url)
    missing = [c for c in NEEDED_COLUMNS if c not in columns]
    print(f"{len(columns)} columns; missing expected columns: {missing or 'none'}")

    print("Counting rows per filter ...")
    counts = count_rows(con, src, cfg)
    for k, v in counts.items():
        print(f"  {k:28s} {v:>10,}")

    print("Value distributions ...")
    nutriscore_values = value_counts(con, src, "nutriscore_grade")
    nova_values = value_counts(con, src, "nova_group")
    lang_values = ingredient_lang_counts(con, src)
    print("  nutriscore_grade:", nutriscore_values)
    print("  nova_group:", nova_values)
    print("  ingredients_text langs:", lang_values)

    # A few real examples so the structure is visible, not just described.
    examples = con.execute(
        f"SELECT code, ingredients_text FROM {src} "
        "WHERE len(ingredients_text) > 1 AND list_contains(countries_tags, 'en:india') LIMIT 3"
    ).fetchall()

    path = write_result(
        "schema.json" if not args.limit else "schema_smoke.json",
        {
            "source": url,
            "rows_counted_from": counted_from,
            "limit": args.limit,
            "n_columns": len(columns),
            "columns": columns,
            "needed_columns_missing": missing,
            "ingredient_text_storage": (
                "ingredients_text is a LIST of STRUCT(lang, text), one entry per "
                "language; see ingredients_text_lang_counts for the lang keys"
            ),
            "row_counts": counts,
            "nutriscore_grade_values": nutriscore_values,
            "nova_group_values": nova_values,
            "ingredients_text_lang_counts": lang_values,
            "ingredients_text_examples": [
                {"code": code, "ingredients_text": txt} for code, txt in examples
            ],
        },
        config=cfg,
    )
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
