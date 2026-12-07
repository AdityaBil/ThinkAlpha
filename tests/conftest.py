from __future__ import annotations

from datetime import datetime

import pytest

from alpha.knowledge.vector_store import InMemoryVectorStore
from alpha.llm import HashingEmbedder
from alpha.schemas import Chunk, ChunkMeta, DocType, SourceType
from alpha.utils import stable_id


def make_chunk(text: str, *, as_of: datetime, ticker: str = "TEST",
               section: str = "item 7", cid: str | None = None) -> Chunk:
    return Chunk(
        meta=ChunkMeta(
            chunk_id=cid or f"c_{stable_id(text, as_of)[:12]}",
            doc_id="d1", ticker=ticker, source_type=SourceType.SEC_FILING,
            doc_type=DocType.TEN_K, as_of=as_of, section=section,
        ),
        text=text,
    )


@pytest.fixture
def store() -> InMemoryVectorStore:
    return InMemoryVectorStore(HashingEmbedder(dim=256))
