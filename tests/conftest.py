"""Shared fixtures.

Database tests run against a throwaway database created for the test session
on the same Postgres server (CITEWISE_TEST_ADMIN_URL, default: the local
docker-compose database). They are skipped, not failed, if Postgres is down.
Models are replaced by deterministic fakes, so tests need no downloads.
"""

import os
import uuid

import psycopg
import pytest

from citewise.config import Settings
from citewise.embeddings import HashEmbedder
from citewise.llm import ExtractiveProvider

ADMIN_URL = os.environ.get(
    "CITEWISE_TEST_ADMIN_URL",
    "postgresql://citewise:citewise_local_only@127.0.0.1:5433/citewise",
)


@pytest.fixture(scope="session")
def database_url():
    name = f"citewise_test_{uuid.uuid4().hex[:8]}"
    try:
        admin = psycopg.connect(ADMIN_URL, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("Postgres not reachable; start it with `docker compose up -d`")
    admin.execute(f'CREATE DATABASE "{name}"')
    base, _, _ = ADMIN_URL.rpartition("/")
    yield f"{base}/{name}"
    admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
    admin.close()


@pytest.fixture
def runtime(database_url):
    from citewise import db
    from citewise.runtime import Runtime

    settings = Settings(database_url=database_url, llm_provider="extractive")
    rt = Runtime(
        settings,
        embedder=HashEmbedder(),
        provider=ExtractiveProvider(),
        use_reranker=False,
    )
    yield rt
    with rt.pool.connection() as conn:
        db.reset(conn)
    rt.close()
