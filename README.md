# CiteWise

**Ask questions about a document collection and get answers where every claim cites, and quotes, the exact passage it came from. If the documents don't contain the answer, it says "not found" instead of guessing.**

Collections are organised by **category**: Developer Docs, Government & Law, Finance & Tax, or Custom. A category is a configuration file (how to split documents, retrieval settings, answer rules, disclaimer), so new domains need no code changes.

Runs fully locally and free: local embedding and re-ranking models, PostgreSQL + pgvector. Claude or Gemini write the answers if you add a key; without one it runs offline and shows the best-matching quotes.

## Results

Measured by the built-in evaluation suite (`uv run citewise eval`, 43 questions, including questions the documents cannot answer):

| Category | hit@3 | MRR | Unanswerable correctly refused | Answerable wrongly refused | Citations verified |
|---|---|---|---|---|---|
| Developer Docs (Python PEPs) | 0.92 | 0.88 | 100% | 0% | 100% |
| Finance & Tax (SEBI REIT Regulations) | 0.90 | 0.80 | 100% | 0% | 100% |
| Government & Law (RERA Act, DPDP Act) | 1.00 | 0.94 | 100% | 0% | 100% |

With Gemini writing the answers: **100% / 80% / 83% correct** (Developer Docs / Finance / Law), and the verifier removed the 5–14% of model claims whose quotes were not actually in the source.

What moved the numbers: cross-encoder re-ranking (Developer Docs MRR 0.69 → 0.88) and one-definition-per-chunk splitting of legal definitions (Law MRR 0.80 → 0.94). Refusal thresholds were calibrated on this same set, so treat those two columns as optimistic. See [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md#10-evaluation-evaluationpy-evalyaml).

## How it works

```mermaid
flowchart LR
  F[File: PDF / HTML / MD / reST] --> X[Extract text + pages]
  X --> S[Find structure: headings, sections, definitions]
  S --> C[Chunk with overlap + exact offsets]
  C --> E[Embed locally: bge-small, 384-d]
  E --> DB[(Postgres + pgvector: HNSW + full-text)]
  Q[Question] --> V[Vector search]
  Q --> K[Keyword search]
  DB --> V & K
  V & K --> R[Reciprocal Rank Fusion]
  R --> RR[Cross-encoder re-rank]
  RR --> G{Relevant enough?}
  G -- no --> NF[Not found]
  G -- yes --> L[LLM: JSON claims, each with passage + verbatim quote]
  L --> VF[Verify every quote in its passage]
  VF --> A[Answer with clickable citations]
```

Full explanation, design decisions, trade-offs and Q&A: **[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)**.

## Quick start

Requires Docker and [uv](https://docs.astral.sh/uv/).

```bash
docker compose up -d                    # PostgreSQL 17 + pgvector on localhost:5433
uv sync                                 # Python 3.12 + locked dependencies
uv run citewise starter-pack all        # download and index the public starter documents
uv run citewise serve                   # http://127.0.0.1:8000
```

Optional, for written answers: copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY` (or sign in with `ant auth login`) or `GEMINI_API_KEY`.

Everything in containers: `docker compose --profile app up -d --build`.

## Command line

```bash
uv run citewise categories
uv run citewise ingest ./my-docs --category custom
uv run citewise ask "How much advance can a promoter take before an agreement for sale?" --category government_law
uv run citewise eval --retrieval-only          # retrieval metrics only, no LLM calls
uv run citewise eval                            # full pipeline with the configured answer writer
uv run citewise reset --yes                     # delete all documents and vectors
```

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Database, models and answer provider in use |
| GET | `/api/categories` | Categories with document counts |
| GET / POST | `/api/categories/{id}/documents` | List / upload documents (multipart `file`) |
| POST | `/api/ask` | `{"category": "...", "question": "..."}` → cited answer |
| GET | `/api/documents/{id}/context?start=&end=` | Text around a citation |

Interactive docs at `/docs` when the server is running.

## Project layout

```
src/citewise/
  category_configs/*.yaml   categories (config, not code)
  extract.py sections.py chunking.py     document → structured chunks
  embeddings.py db.py ingest.py          vectors and storage
  retrieve.py                            hybrid search, fusion, re-ranking
  llm.py verify.py answer.py             grounded answers with verified quotes
  evaluation.py                          metrics per category
  api.py web/index.html cli.py runtime.py
eval/          evaluation questions per category (+ results/latest.md)
tests/         41 tests (unit + end-to-end on a real Postgres)
docs/          HOW_IT_WORKS.md: study guide and design notes
```

## Dependencies

Declared in `pyproject.toml`, pinned exactly in `uv.lock` (used by `uv sync --frozen`), and exported for plain pip as `requirements.txt` / `requirements-dev.txt`:

```bash
pip install -r requirements.txt -r requirements-dev.txt && pip install --no-deps -e .
```

## Development

```bash
uv run pytest            # needs `docker compose up -d`; database tests are skipped otherwise
uv run ruff check src tests && uv run ruff format --check src tests
```

CI runs lint and the full test suite against a pgvector service container on every push.

## Limitations

Small evaluation set; no OCR for scanned PDFs (noisy OCR text degrades section labels); no conversation memory; no authentication or multi-tenancy (built as a local tool); cross-encoder re-ranking adds about a second per question on CPU.

## Sources of the starter documents

Python PEPs (public domain, python/peps on GitHub); the Real Estate (Regulation and Development) Act, 2016 and the Digital Personal Data Protection Act, 2023 (Gazette texts, copies hosted by the Government of Tripura and TRAI); SEBI (Real Estate Investment Trusts) Regulations, 2014, consolidated by SEBI. CiteWise is a research aid, not legal, financial or tax advice.
