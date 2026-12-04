# How CiteWise works: study guide and interview prep

One section per part of the system, written as it is built. Each section has:
**what it does**, **why it is built this way**, **trade-offs**, and **interview questions with answers**.
If you can answer every question in this file without looking, you can defend the whole project.

---

## 0. The big picture (memorise this first)

**One-line pitch:** "CiteWise is a multi-domain RAG system: you pick a category (Developer Docs, Government & Law, Finance & Tax), add documents, and ask questions. Every answer cites the exact passage it came from, or the system says 'not found' instead of guessing. Answer quality is measured per category."

**Two flows:**

```
INGEST (once per document)
  file -> extract text -> chunk -> embed each chunk -> store (text + vector + offsets) in Postgres/pgvector

ASK (every question)
  question -> embed -> find nearest chunks (vector + keyword search) -> re-rank
           -> LLM writes an answer using ONLY those chunks, citing them -> check citations -> answer or "not found"
```

**Key terms:**
| Term | Meaning in one line |
|---|---|
| RAG | Retrieve relevant passages, then Generate an answer from them |
| Chunk | A piece of a document small enough to embed and cite (~1,000 characters) |
| Embedding | A list of numbers (for example 384) that represents a text's meaning; similar meaning means nearby vectors |
| Vector database | A store that can quickly find the vectors nearest a query vector (we use pgvector inside PostgreSQL) |
| Category | A configuration (splitting rules, prompt rules, safeguards, test questions) for one kind of document |
| Evaluation | Measuring how often retrieval finds the right passage and how often answers are faithful to it |

**Why RAG instead of pasting documents into the LLM:**
1. Documents don't fit: a collection can be millions of words, and even huge context windows have limits.
2. Cost and latency: you pay for and wait on every token, on every question.
3. Accuracy: models miss facts buried in very long prompts.
4. Citations: if the model sees only 5 passages, you know exactly what it used.
5. Freshness: add a document and it is searchable immediately, with no retraining.

**Stack:** Python 3.12, uv (locked dependencies), FastAPI (API), PostgreSQL 17 + pgvector 0.8 (storage and vector search) in Docker, pytest + ruff (tests and lint).

---

## 1. Chunking (`src/citewise/chunking.py`)

### What it does
Splits a document's text into pieces of at most `max_chars` characters (default 1,000), each overlapping the previous by about `overlap` characters (default 150). Each `Chunk` records `text`, `start`, `end` (character offsets into the original document) and `index`.

### How the algorithm works, step by step
1. Start at position `pos = 0`; skip any whitespace.
2. The chunk may extend at most to `limit = pos + max_chars`.
3. Inside that window, look **backwards from the limit** for the best natural break, in priority order: paragraph break (`\n\n`), line break, sentence end (`. `, `? `, `! `), semicolon, space. The first separator that gives a reasonably full chunk (at least half of `max_chars`) wins.
4. If none exists (for example a 5,000-character string with no spaces), **hard cut** at the limit.
5. Trim trailing whitespace and save the chunk with its exact offsets.
6. The next chunk starts `overlap` characters **before** this one ended, moved forward to the start of a word.
7. Repeat until the end of the text.

### Why it is built this way
| Decision | Reason |
|---|---|
| Cut at natural boundaries | A chunk should hold complete thoughts. Cutting mid-sentence produces fragments that embed poorly and read badly in a citation. |
| Overlap | A fact spanning a boundary would otherwise be split in half and found by neither chunk. With overlap, at least one chunk has it whole. |
| Exact offsets (`start`, `end`) | Citations must point to the precise place in the original document, and the UI can highlight it. A test enforces `text[start:end] == chunk.text`. |
| A minimum chunk size before accepting a break | Prevents runs of tiny chunks, and guarantees the loop always moves forward (no infinite loop). |
| Generic splitter, category-specific boundaries later | Developer docs split best at Markdown headings and code blocks; laws at "Section N". Categories will choose *where* the boundaries are; this function decides *how* to cut. |

### Trade-offs to be ready for
- **Chunk too big:** the embedding becomes a blurry average of several topics and matches no question well; citations are vague; more tokens per answer.
- **Chunk too small:** pieces lose context ("the promoter shall not…", without the section heading saying which law); you need more chunks to answer; more vectors to store.
- **Overlap too large:** duplicate text, more storage and embedding cost, and the same passage retrieved twice.
- **No overlap:** facts on a boundary get lost.
- **Characters vs tokens:** we measure in characters because it is simple and model-independent; roughly 4 characters ≈ 1 English token, so 1,000 chars ≈ 250 tokens. A token-based limit is a possible refinement.

### Tests (`tests/test_chunking.py`, 14 tests)
Empty input; chunk size limit; offsets map back exactly; every word is covered by some chunk; consecutive chunks overlap and move forward; paragraph breaks preferred; no chunk starts mid-word; hard cut when there are no spaces; sequential indexes; invalid settings rejected.

### Interview questions
**Q: Why do you chunk documents at all?**
A: Embedding models and LLM context windows have size limits, and a whole document embeds as one blurry vector. Chunks let retrieval find the specific passage that answers a question, and let me cite it.

**Q: How did you choose 1,000 characters and 150 overlap?**
A: They are a starting point (about 250 tokens, roughly a paragraph or two). The real answer is: I measure. The evaluation suite reports retrieval accuracy per category, and chunk size is one of the settings I tune against it. Different categories can use different sizes.

**Q: What happens with a table or code block?**
A: The generic splitter would cut it at the best boundary it finds, which can split a table. That is why categories have their own boundary rules: Developer Docs keep code blocks whole, Finance keeps table rows together.

**Q: Why store character offsets?**
A: So every citation points at the exact span in the original document, can be highlighted, and can be verified. If the model claims a quote, I can check it actually appears at that location.

**Q: How do you know the chunker never loses text?**
A: A test checks that every non-whitespace character of the document falls inside at least one chunk, and another that every chunk's offsets reproduce its text exactly.

**Q: Could the loop run forever?**
A: No. Each chunk must be longer than the overlap, so the next start is always strictly after the current start. There's also a hard cut when no boundary exists.
