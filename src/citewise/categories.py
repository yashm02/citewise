"""Categories: one YAML file per kind of document collection.

A category is configuration, not code. It decides how documents are split
(structure style and chunk size), how much is retrieved and how strict the
"not found" threshold is, what extra rules the answer must follow, and which
public documents make up its starter pack. Adding a category means adding a
YAML file under `src/citewise/category_configs/`.
"""

from functools import lru_cache
from importlib import resources
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class ChunkingConfig(BaseModel):
    # headings: Markdown "#" and reStructuredText underlined titles
    # legal:    numbered sections / regulations ("13. (1) The promoter ...")
    # none:     the whole document is one section
    structure: Literal["headings", "legal", "none"] = "none"
    section_label: str = "Section"  # "Section 13", "Regulation 13"
    max_chars: int = Field(default=1000, gt=0)
    overlap: int = Field(default=150, ge=0)

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self):
        if self.overlap >= self.max_chars:
            raise ValueError("overlap must be smaller than max_chars")
        return self


class RetrievalConfig(BaseModel):
    top_k: int = Field(default=6, gt=0)  # passages given to the LLM
    candidates: int = Field(default=30, gt=0)  # per search method, before fusion
    rerank: bool = True  # cross-encoder re-ranking of the fused candidates
    # Below this cosine similarity for the best vector match, answer "not found"
    # without calling the LLM. Calibrated with the evaluation set.
    min_similarity: float = Field(default=0.55, ge=0, le=1)


class AnswerConfig(BaseModel):
    guidance: str = ""  # extra instructions added to the system prompt
    disclaimer: str | None = None  # shown under every answer


class StarterDocument(BaseModel):
    title: str
    url: str
    filename: str
    note: str = ""


class Category(BaseModel):
    id: str
    name: str
    description: str
    chunking: ChunkingConfig = ChunkingConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    answer: AnswerConfig = AnswerConfig()
    starter_pack: list[StarterDocument] = []


@lru_cache
def load_categories() -> dict[str, Category]:
    folder = resources.files("citewise").joinpath("category_configs")
    found: dict[str, Category] = {}
    for item in sorted(folder.iterdir(), key=lambda p: p.name):
        if not item.name.endswith(".yaml"):
            continue
        category = Category.model_validate(yaml.safe_load(item.read_text("utf-8")))
        if category.id in found:
            raise ValueError(f"duplicate category id: {category.id}")
        found[category.id] = category
    return found


def get_category(category_id: str) -> Category:
    categories = load_categories()
    if category_id not in categories:
        known = ", ".join(categories)
        raise KeyError(f"unknown category '{category_id}' (known: {known})")
    return categories[category_id]
