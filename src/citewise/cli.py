"""Command line: `uv run citewise <command>`.

categories                     list categories and how many documents each has
starter-pack <category|all>    download the category's public documents and add them
ingest <path> --category C     add a file, or every supported file in a folder
ask "question" --category C    ask a question (add --json for the full result)
eval [--category C]            run the evaluation suite (--retrieval-only: no LLM)
serve                          start the web app and API on http://127.0.0.1:8000
reset --yes                    delete every document and vector
"""

import argparse
import json
import sys
import textwrap
import urllib.request
from pathlib import Path

from citewise.categories import get_category, load_categories
from citewise.config import get_settings
from citewise.extract import SUPPORTED


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="citewise", description="Cited answers from your documents."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("categories")
    p = sub.add_parser("starter-pack")
    p.add_argument("category")
    p = sub.add_parser("ingest")
    p.add_argument("path", type=Path)
    p.add_argument("--category", required=True)
    p = sub.add_parser("ask")
    p.add_argument("question")
    p.add_argument("--category", required=True)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("eval")
    p.add_argument("--category")
    p.add_argument("--retrieval-only", action="store_true")
    p.add_argument("--no-rerank", action="store_true")
    p = sub.add_parser("serve")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p = sub.add_parser("reset")
    p.add_argument("--yes", action="store_true")

    args = parser.parse_args(argv)
    handler = globals()[f"cmd_{args.command.replace('-', '_')}"]
    return handler(args) or 0


def _runtime(**kwargs):
    from citewise.runtime import Runtime

    return Runtime(get_settings(), **kwargs)


def cmd_categories(args) -> int:
    rt = _runtime(use_reranker=False)
    with rt.pool.connection() as conn:
        counts = dict(
            conn.execute(
                "SELECT category, count(*) FROM documents GROUP BY 1"
            ).fetchall()
        )
    for c in load_categories().values():
        print(f"{c.id:16} {counts.get(c.id, 0):3} docs  {c.name}: {c.description}")
    rt.close()
    return 0


def cmd_starter_pack(args) -> int:
    from citewise.ingest import ingest_path

    ids = list(load_categories()) if args.category == "all" else [args.category]
    rt = _runtime(use_reranker=False)
    settings = get_settings()
    for cid in ids:
        category = get_category(cid)
        folder = settings.data_dir / "raw" / cid
        folder.mkdir(parents=True, exist_ok=True)
        for doc in category.starter_pack:
            path = folder / doc.filename
            if not path.exists():
                print(f"downloading {doc.title} ...")
                _download(doc.url, path)
            with rt.pool.connection() as conn:
                r = ingest_path(conn, rt.embedder, category, path, title=doc.title)
            state = (
                "already indexed"
                if r.duplicate
                else f"{r.chunks} chunks in {r.seconds}s"
            )
            print(f"[{cid}] {doc.title}: {state}")
    rt.close()
    return 0


def _download(url: str, path: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (CiteWise)"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    if path.suffix == ".pdf" and not data.startswith(b"%PDF"):
        raise RuntimeError(f"{url} did not return a PDF (blocked or moved?)")
    path.write_bytes(data)


def cmd_ingest(args) -> int:
    from citewise.ingest import ingest_path

    category = get_category(args.category)
    files = (
        sorted(p for p in args.path.rglob("*") if p.suffix.lower() in SUPPORTED)
        if args.path.is_dir()
        else [args.path]
    )
    rt = _runtime(use_reranker=False)
    for f in files:
        with rt.pool.connection() as conn:
            r = ingest_path(conn, rt.embedder, category, f)
        print(
            f"{f.name}: {'already indexed' if r.duplicate else f'{r.chunks} chunks in {r.seconds}s'}"
        )
    rt.close()
    return 0


def cmd_ask(args) -> int:
    from citewise.answer import ask

    category = get_category(args.category)
    rt = _runtime()
    with rt.pool.connection() as conn:
        result = ask(
            conn, rt.embedder, rt.provider, category, args.question, rt.reranker
        )
    rt.close()
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(f"[{result.status}] via {result.provider} ({result.model})\n")
    if result.status == "answered":
        print(textwrap.fill(result.answer, 100))
        print("\nSources:")
        for c in result.citations:
            where = ", ".join(
                x
                for x in [c.section, f"p. {c.page_start}" if c.page_start else None]
                if x
            )
            print(f'  [{c.number}] {c.title} ({where})\n      "{c.quote}"')
    else:
        print(result.message)
    if result.disclaimer:
        print(f"\n{result.disclaimer}")
    print(f"\n{result.timings_ms}")
    return 0


def cmd_eval(args) -> int:
    from citewise.evaluation import run_eval

    return run_eval(
        categories=[args.category] if args.category else None,
        retrieval_only=args.retrieval_only,
        rerank=not args.no_rerank,
    )


def cmd_serve(args) -> int:
    import uvicorn

    uvicorn.run("citewise.api:app", host=args.host, port=args.port)
    return 0


def cmd_reset(args) -> int:
    if not args.yes:
        print("This deletes every document and vector. Re-run with --yes to confirm.")
        return 1
    import psycopg

    from citewise import db

    with psycopg.connect(get_settings().database_url) as conn:
        db.reset(conn)
    print("Database cleared.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
