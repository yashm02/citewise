"""HTTP API (FastAPI) and the single-page web app.

  GET  /api/health                        database, models and answer provider in use
  GET  /api/categories                    categories with document counts
  GET  /api/categories/{id}/documents     documents in one category
  POST /api/categories/{id}/documents     upload a file (multipart "file") and index it
  POST /api/ask                           {"category": ..., "question": ...} -> cited answer
  GET  /api/documents/{id}/context        text around a citation, for the viewer
  GET  /                                  the web app

Long-lived objects (DB pool, models) live in one Runtime created at startup.
Endpoints are plain `def`, so FastAPI runs them in a thread pool and the CPU-
bound embedding work does not block the event loop.
"""

from contextlib import asynccontextmanager
from importlib import resources
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from citewise.answer import ask
from citewise.categories import get_category, load_categories
from citewise.config import get_settings
from citewise.extract import SUPPORTED, UnsupportedFile
from citewise.ingest import ingest_bytes


class AskRequest(BaseModel):
    category: str
    question: str = Field(min_length=3, max_length=500)


def create_app(runtime=None) -> FastAPI:
    """Build the app. Pass ``runtime`` to reuse one (tests); the app then does
    not close it, because it does not own it."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if runtime is not None:
            app.state.rt = runtime
            yield
            return
        from citewise.runtime import Runtime

        app.state.rt = Runtime(get_settings())
        yield
        app.state.rt.close()

    app = FastAPI(title="CiteWise", version="0.1.0", lifespan=lifespan)

    def rt():
        return app.state.rt

    def category_or_404(category_id: str):
        try:
            return get_category(category_id)
        except KeyError as e:
            raise HTTPException(404, str(e)) from e

    @app.get("/api/health")
    def health():
        with rt().pool.connection() as conn:
            chunks = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        return {
            "status": "ok",
            "chunks": chunks,
            "embedding_model": rt().embedder.name,
            "reranker": rt().reranker is not None,
            "provider": rt().provider.name,
            "model": getattr(rt().provider, "model", ""),
        }

    @app.get("/api/categories")
    def categories():
        with rt().pool.connection() as conn:
            counts = dict(
                conn.execute("SELECT category, count(*) FROM documents GROUP BY 1").fetchall()
            )
        return [
            {
                "id": c.id,
                "name": c.name,
                "description": c.description,
                "documents": counts.get(c.id, 0),
                "disclaimer": c.answer.disclaimer,
            }
            for c in load_categories().values()
        ]

    @app.get("/api/categories/{category_id}/documents")
    def documents(category_id: str):
        category = category_or_404(category_id)
        with rt().pool.connection() as conn:
            rows = conn.execute(
                "SELECT d.id, d.title, d.source, d.created_at,"
                " (SELECT count(*) FROM chunks c WHERE c.document_id = d.id)"
                " FROM documents d WHERE d.category = %s ORDER BY d.id",
                (category.id,),
            ).fetchall()
        return [
            {
                "id": r[0],
                "title": r[1],
                "source": r[2],
                "added": r[3].isoformat(),
                "chunks": r[4],
            }
            for r in rows
        ]

    @app.post("/api/categories/{category_id}/documents")
    def upload(category_id: str, file: UploadFile = File(...)):  # noqa: B008
        category = category_or_404(category_id)
        name = Path(file.filename or "upload").name
        if Path(name).suffix.lower() not in SUPPORTED:
            raise HTTPException(415, f"Unsupported file type. Use: {', '.join(sorted(SUPPORTED))}")
        limit = rt().settings.max_upload_mb * 1024 * 1024
        data = file.file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"File larger than {rt().settings.max_upload_mb} MB")
        try:
            with rt().pool.connection() as conn:
                report = ingest_bytes(conn, rt().embedder, category, name, data)
        except (UnsupportedFile, ValueError) as e:
            raise HTTPException(422, str(e)) from e
        return {
            "document_id": report.document_id,
            "title": report.title,
            "chunks": report.chunks,
            "duplicate": report.duplicate,
            "seconds": report.seconds,
        }

    @app.post("/api/ask")
    def ask_endpoint(req: AskRequest):
        category = category_or_404(req.category)
        with rt().pool.connection() as conn:
            result = ask(
                conn,
                rt().embedder,
                rt().provider,
                category,
                req.question,
                rt().reranker,
            )
        return result.to_dict()

    @app.get("/api/documents/{document_id}/context")
    def context(document_id: int, start: int, end: int, pad: int = 400):
        with rt().pool.connection() as conn:
            row = conn.execute(
                "SELECT title, text FROM documents WHERE id = %s", (document_id,)
            ).fetchone()
        if row is None:
            raise HTTPException(404, "document not found")
        title, text = row
        if not 0 <= start <= end <= len(text):
            raise HTTPException(422, "offsets out of range")
        a, b = max(0, start - pad), min(len(text), end + pad)
        return {
            "title": title,
            "before": text[a:start],
            "quote": text[start:end],
            "after": text[end:b],
        }

    @app.get("/", response_class=HTMLResponse)
    def index():
        return resources.files("citewise").joinpath("web/index.html").read_text("utf-8")

    return app


app = create_app()
