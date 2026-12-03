"""Request and response schemas for the API (see ARCHITECTURE.md section 4.6).

Pydantic validates requests and documents the API: FastAPI turns these classes
into the OpenAPI page at /docs.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

DISCLAIMER = "Informational only: an estimate from the ingredient list, not dietary or medical advice."


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000,
                      description="Ingredient list, or the whole label text (the ingredient section is found automatically).",
                      examples=["Ingredients: wheat flour, sugar, palm oil, emulsifier (INS 322), flavouring"])


class NovaVerdict(BaseModel):
    group: int = Field(..., ge=1, le=4, description="1 = unprocessed ... 4 = ultra-processed")
    confidence: float = Field(..., description="model probability of this group")
    probabilities: dict[str, float]


class NutriscoreVerdict(BaseModel):
    grade: str = Field(..., description="a (best) ... e (worst), estimated from ingredients only")
    confidence: float
    probabilities: dict[str, float]


class IngredientInfluence(BaseModel):
    text: str
    influence: float | None = Field(None, description="drop in the NOVA verdict's log-odds when this item is "
                                                      "removed; positive = pushed towards the verdict")
    nutriscore_influence: float | None = None
    note: str | None = None


class OcrInfo(BaseModel):
    engine: str | None
    confidence: float | None
    header_found: bool


class AnalyzeResponse(BaseModel):
    status: Literal["ok", "could_not_read"]
    reason: str | None = Field(None, description="why the label could not be read (status = could_not_read)")
    ingredients_text: str = Field("", description="the normalised ingredient list the model saw")
    nova: NovaVerdict | None = None
    nutriscore: NutriscoreVerdict | None = None
    ingredients: list[IngredientInfluence] = Field(default_factory=list,
                                                   description="most influential on the NOVA verdict first")
    ocr: OcrInfo | None = None
    food_score: float | None = Field(None, description="share of list items containing a known food word "
                                                       "(0..1); low = probably not an ingredient list")
    timings_ms: dict[str, float] = Field(default_factory=dict)
    scan_id: str | None = Field(None, description="id in the scan history; set when the request sent X-Client-Id")
    disclaimer: str = DISCLAIMER


# --- scan history ----------------------------------------------------------------


class ScanSummary(BaseModel):
    """One row of the history list: enough to show it without the full result."""
    id: str
    created_at: datetime
    kind: Literal["photo", "text"]
    name: str | None
    status: Literal["ok", "could_not_read"]
    nova_group: int | None
    nutriscore_grade: str | None
    preview: str = Field(..., description="start of the ingredient text")


class ScanPage(BaseModel):
    items: list[ScanSummary]
    total: int
    limit: int
    offset: int


class ScanDetail(ScanSummary):
    result: AnalyzeResponse


class RenameRequest(BaseModel):
    name: str | None = Field(None, max_length=120, description="product name; null or empty removes it")


# --- ask about this label ----------------------------------------------------------


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=300, examples=["What is E322?"])


class Citation(BaseModel):
    id: int
    kind: str
    text: str


class AskResponse(BaseModel):
    question: str
    answer: str
    answerable: bool = Field(..., description="false when the facts LabelLens has cannot answer the question")
    citations: list[Citation] = Field(..., description="the facts the answer is based on")
    warnings: list[str] = Field(default_factory=list, description="e.g. 'unverified: the answer cites no facts'")
    model: str
    seconds: float
    disclaimer: str = DISCLAIMER


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model: str
    ocr_engine: str
    ask_available: bool = Field(False, description="is the LLM for 'Ask about this label' reachable")
