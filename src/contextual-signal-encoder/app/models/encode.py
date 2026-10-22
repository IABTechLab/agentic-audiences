"""Models for contextual signal encoding.

The output is an ORTB-compatible embedding segment using the model descriptor
fields defined in specs/v1.0/embedding_format.schema.json — this encoder is a
reference implementation that produces embeddings conforming to the existing spec.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class EncodeRequest(BaseModel):
    text: str | None = Field(default=None, description="Raw text content.")
    url: str | None = Field(default=None, description="URL to fetch and extract text from.")
    format: Literal["scoring", "ortb"] = Field(
        default="scoring",
        description="'scoring': the shape POST /score reads (float list, string type). "
        "'ortb': the OpenRTB Agentic Audiences community extension envelope at "
        "segment.ext.aa (Base64 little-endian float32 vector, type [2] = contextual).",
    )


class EmbeddingExt(BaseModel):
    """Matches the scoring service's EmbeddingSegmentExt schema.

    Fields align with specs/v1.0/embedding_format.schema.json:
    - model → model.id
    - dimension → model.dimension
    - type → signal type (context, identity, etc.)
    - version → model.version
    - embedding_space_id → model.embedding_space_id
    - metric → model.metric
    """

    ver: str = "1.0"
    vector: list[float]
    model: str
    dimension: int
    type: str
    version: str = Field(description="Model version (per embedding_format.schema.json).")
    embedding_space_id: str = Field(
        description="Embedding space URI (per embedding_format.schema.json). "
        "Two vectors are comparable only within the same space.",
    )
    metric: str = Field(default="cosine", description="Similarity metric: cosine, dot, or l2.")


class AgenticAudiencesExt(BaseModel):
    """segment.ext.aa as defined by the OpenRTB Agentic Audiences community extension:
    https://github.com/InteractiveAdvertisingBureau/openrtb/blob/main/extensions/community_extensions/agentic-audiences.md
    """

    ver: str = "1.0.0"
    vector: str = Field(description="Base64 (RFC 4648) of little-endian IEEE 754 float32 values.")
    dimension: int
    model: str
    type: list[int] = Field(default_factory=lambda: [2], description="2 = contextual.")


class OrtbSegmentExt(BaseModel):
    aa: AgenticAudiencesExt


class Segment(BaseModel):
    id: str
    name: str | None = None
    ext: EmbeddingExt | OrtbSegmentExt


class ContextualData(BaseModel):
    id: str = "contextual-signal-encoder"
    name: str = "contextual-embeddings"
    segment: list[Segment]


class EncodeResponse(BaseModel):
    data: ContextualData
    source: str
    content_length: int
