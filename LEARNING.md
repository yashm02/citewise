# CiteWise: learning journal

Write every entry in your own words. If you can't explain it here, you can't explain it in an interview.

---

## Lesson 1: What RAG is (2026-12-03)

**RAG** = Retrieve the few passages relevant to a question, then Generate an answer using only those passages, with citations.

```
documents -> chunks -> embeddings -> vector database
question  -> embedding -> nearest chunks -> LLM answers from them, with citations -> evaluate
```

### My first answers (before the lesson, kept as-is)
- Q1 (why not paste everything into the LLM): it will take a lot of time every time, more tokens, more storage.
- Q2 (chunk size): too big: wrong or extra info is shared, more than required; we need to make it easy for the user instead of making them read more.
- Q3 (how to check correctness): didn't know.

### What I understand now (rewrite in your own words)
- Q1:
- Q2 (too big AND too small):
- Q3 (retrieval vs answer quality vs refusal):

## Setup (2026-12-03): what each piece is for
- **uv:** 
- **pyproject.toml / uv.lock:** 
- **Docker / docker-compose.yml:** 
- **pgvector:** 
- **Why the database port is bound to 127.0.0.1:** 
