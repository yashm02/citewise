"""Measure CiteWise per category, so changes are judged by numbers, not by feel.

Retrieval metrics (did the right passage come back?):
  hit@1, hit@3, hit@k — share of answerable questions whose correct passage is
                         in the top 1 / 3 / k results;
  MRR                  — mean of 1/rank of the correct passage (0 if absent).
Refusal metrics:
  unanswerable_refused — questions NOT covered by the documents that correctly
                         got "not found" (higher is better);
  false_refusals       — answerable questions wrongly refused (lower is better).
Answer metrics (skipped with --retrieval-only):
  correct              — answered, and the answer or its quotes contain the
                         expected facts;
  citation_precision   — claims that survived verification / all claims made.

A case's expected phrases are first checked against the documents themselves,
so a typo in the test set is reported as an invalid case, never as a failure.
"""

import json
import re
import statistics
import time
from datetime import datetime
from pathlib import Path

import yaml

from citewise.answer import ask
from citewise.categories import get_category
from citewise.config import get_settings
from citewise.llm import ExtractiveProvider
from citewise.retrieve import search

EVAL_DIR = Path("eval")


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def load_cases(category_id: str) -> list[dict]:
    data = yaml.safe_load((EVAL_DIR / f"{category_id}.yaml").read_text("utf-8"))
    for case in data["cases"]:
        case.setdefault("answerable", True)
        case.setdefault("expect", [])
        case.setdefault("answer_has", [])
    return data["cases"]


def run_eval(categories=None, retrieval_only=False, rerank=True, runtime=None) -> int:
    from citewise.runtime import Runtime

    ids = categories or sorted(p.stem for p in EVAL_DIR.glob("*.yaml"))
    rt = runtime or Runtime(
        get_settings(),
        use_reranker=rerank,
        provider=ExtractiveProvider() if retrieval_only else None,
    )
    mode = "retrieval-only" if retrieval_only else f"full ({rt.provider.name})"
    print(
        f"CiteWise evaluation — mode: {mode}, rerank: {rerank and rt.reranker is not None}\n"
    )

    report = {"mode": mode, "rerank": bool(rerank and rt.reranker), "categories": {}}
    for cid in ids:
        report["categories"][cid] = _eval_category(rt, cid, retrieval_only)
    if runtime is None:
        rt.close()

    _print_table(report)
    out_dir = EVAL_DIR / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (out_dir / f"{stamp}.json").write_text(json.dumps(report, indent=2))
    (out_dir / "latest.md").write_text(_markdown(report))
    print(f"\nSaved eval/results/{stamp}.json and eval/results/latest.md")
    return 0


def _eval_category(rt, cid: str, retrieval_only: bool) -> dict:
    category = get_category(cid)
    cases = load_cases(cid)
    with rt.pool.connection() as conn:
        doc_texts = [
            norm(t)
            for (t,) in conn.execute(
                "SELECT text FROM documents WHERE category = %s", (cid,)
            )
        ]
    invalid = [
        c["id"]
        for c in cases
        if c["answerable"]
        and not any(all(norm(p) in t for p in c["expect"]) for t in doc_texts)
    ]

    rows = []
    for case in cases:
        if case["id"] in invalid:
            continue
        with rt.pool.connection() as conn:
            t = time.perf_counter()
            retrieval = search(
                conn, rt.embedder, category, case["question"], rt.reranker
            )
            rank = next(
                (
                    i
                    for i, h in enumerate(retrieval.hits, start=1)
                    if all(norm(p) in norm(h.text) for p in case["expect"])
                ),
                None,
            )
            row = {
                "id": case["id"],
                "answerable": case["answerable"],
                "rank": rank if case["answerable"] else None,
                "best_similarity": round(retrieval.best_similarity, 3),
                "gate_refused": (
                    not retrieval.hits
                    or retrieval.best_similarity < category.retrieval.min_similarity
                ),
            }
            if not retrieval_only:
                result = ask(
                    conn,
                    rt.embedder,
                    rt.provider,
                    category,
                    case["question"],
                    rt.reranker,
                    retrieval=retrieval,
                )
                blob = norm(
                    result.answer + " " + " ".join(c.quote for c in result.citations)
                )
                row.update(
                    status=result.status,
                    correct=result.status == "answered"
                    and all(norm(p) in blob for p in case["answer_has"]),
                    claims_kept=len(result.citations),
                    claims_rejected=result.rejected_claims,
                    input_tokens=result.usage.get("input_tokens"),
                    output_tokens=result.usage.get("output_tokens"),
                    message=result.message,
                )
            row["latency_ms"] = round((time.perf_counter() - t) * 1000)
        rows.append(row)
    return _summarise(rows, invalid, retrieval_only, category.retrieval.top_k)


def _summarise(
    rows: list[dict], invalid: list[str], retrieval_only: bool, k: int
) -> dict:
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]

    def share(items, pred):
        return (
            round(sum(1 for r in items if pred(r)) / len(items), 3) if items else None
        )

    if retrieval_only:
        refused = lambda r: r["gate_refused"]
    else:
        refused = lambda r: r["status"] == "not_found"

    summary = {
        "cases": len(rows),
        "invalid_cases": invalid,
        "hit@1": share(ans, lambda r: r["rank"] == 1),
        "hit@3": share(ans, lambda r: r["rank"] is not None and r["rank"] <= 3),
        f"hit@{k}": share(ans, lambda r: r["rank"] is not None),
        "mrr": round(
            statistics.mean((1 / r["rank"]) if r["rank"] else 0 for r in ans), 3
        )
        if ans
        else None,
        "unanswerable_refused": share(unans, refused),
        "false_refusals": share(ans, refused),
        "similarity_answerable_min": min(
            (r["best_similarity"] for r in ans), default=None
        ),
        "similarity_unanswerable_max": max(
            (r["best_similarity"] for r in unans), default=None
        ),
        "median_latency_ms": statistics.median(r["latency_ms"] for r in rows)
        if rows
        else None,
        "rows": rows,
    }
    if not retrieval_only:
        kept = sum(r["claims_kept"] for r in rows)
        rejected = sum(r["claims_rejected"] for r in rows)
        summary["correct"] = share(ans, lambda r: r["correct"])
        summary["citation_precision"] = (
            round(kept / (kept + rejected), 3) if kept + rejected else None
        )
        summary["errors"] = sum(1 for r in rows if r["status"] == "error")
    return summary


_COLUMNS = [
    "cases",
    "hit@1",
    "hit@3",
    "mrr",
    "unanswerable_refused",
    "false_refusals",
    "correct",
    "citation_precision",
    "median_latency_ms",
]


def _print_table(report: dict) -> None:
    print(f"{'category':16}" + "".join(f"{c:>22}" for c in _COLUMNS))
    for cid, s in report["categories"].items():
        print(f"{cid:16}" + "".join(f"{s.get(c, '-')!s:>22}" for c in _COLUMNS))
        if s["invalid_cases"]:
            print(
                f"   invalid cases (expected text not in documents): {s['invalid_cases']}"
            )
        misses = [r["id"] for r in s["rows"] if r["answerable"] and r["rank"] is None]
        if misses:
            print(f"   retrieval misses: {misses}")
        print(
            f"   similarity: answerable min {s['similarity_answerable_min']}, "
            f"unanswerable max {s['similarity_unanswerable_max']}"
        )


def _markdown(report: dict) -> str:
    lines = [
        f"# Evaluation results ({report['mode']}, rerank={report['rerank']})",
        "",
        "| category | " + " | ".join(_COLUMNS) + " |",
        "|---|" + "---|" * len(_COLUMNS),
    ]
    for cid, s in report["categories"].items():
        lines.append(
            f"| {cid} | " + " | ".join(str(s.get(c, "-")) for c in _COLUMNS) + " |"
        )
    return "\n".join(lines) + "\n"
