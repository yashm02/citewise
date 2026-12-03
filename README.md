# CiteWise

Ask questions about a document collection and get answers **with citations**, or an honest "not found".
Collections are organised by **category** (Developer Docs, Government & Law, Finance & Tax, with more to come); each category is a configuration, not new code.

Status: in development (week 1).

## Local setup
```
docker compose up -d        # PostgreSQL 17 + pgvector 0.8 on localhost:5433
uv sync                     # Python 3.12 + locked dependencies
uv run pytest               # tests
```
