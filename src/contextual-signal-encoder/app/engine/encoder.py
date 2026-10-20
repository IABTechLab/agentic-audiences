"""Core encoder — content in, ORTB segment with spec-defined metadata out."""

from __future__ import annotations

import base64
import struct
import uuid

from app.engine.extractor import extract_text_from_url
from app.models.encode import (
    ContextualData,
    AgenticAudiencesExt,
    EmbeddingExt,
    EncodeRequest,
    EncodeResponse,
    OrtbSegmentExt,
    Segment,
)
from app.providers.base import EmbeddingProvider

MAX_WORDS = 512
TYPE_CONTEXTUAL = 2  # OpenRTB Agentic Audiences extension: 2 = contextual


def encode_vector_b64(values: list[float]) -> str:
    """Little-endian float32, concatenated, standard Base64, as the ORTB extension specifies."""
    return base64.b64encode(struct.pack(f"<{len(values)}f", *values)).decode("ascii")


class ContextualEncoder:

    def __init__(self, provider: EmbeddingProvider) -> None:
        self._provider = provider

    async def encode(self, request: EncodeRequest) -> EncodeResponse:
        if request.url:
            text = await extract_text_from_url(request.url)
            source = "url"
        elif request.text:
            text = request.text
            source = "text"
        else:
            raise ValueError("Either text or url is required.")

        words = text.split()
        if len(words) > MAX_WORDS:
            text = " ".join(words[:MAX_WORDS])

        result = await self._provider.encode_text(text)

        if request.format == "ortb":
            ext = OrtbSegmentExt(aa=AgenticAudiencesExt(
                vector=encode_vector_b64(result.vector),
                dimension=result.dimension,
                model=result.model,
                type=[TYPE_CONTEXTUAL],
            ))
        else:
            ext = EmbeddingExt(
                vector=result.vector,
                model=result.model,
                dimension=result.dimension,
                type="context",
                version=result.version,
                embedding_space_id=result.embedding_space_id,
                metric=result.metric,
            )

        segment = Segment(
            id=f"ctx-{uuid.uuid4().hex[:8]}",
            name=f"contextual-{source}",
            ext=ext,
        )

        return EncodeResponse(
            data=ContextualData(segment=[segment]),
            source=source,
            content_length=len(text),
        )
