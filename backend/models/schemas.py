"""
Pydantic schemas shared across the API and internal agents.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ── Sub-structures ─────────────────────────────────────────────────────────────

class SubTask(BaseModel):
    id: str = Field(..., description="Unique identifier e.g. 'task_1'")
    title: str = Field(..., description="Short title for the subtask")
    description: str = Field(..., description="What needs to be solved/answered")
    dependencies: List[str] = Field(default_factory=list, description="IDs of subtasks this one depends on")
    estimated_complexity: str = Field(default="medium", description="low | medium | high")


class ReasoningStep(BaseModel):
    step_number: int
    subtask_id: str
    thought: str = Field(..., description="Internal chain-of-thought for this step")
    action: str = Field(..., description="What logical operation or analysis is performed")
    result: str = Field(..., description="Output / conclusion of this step")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class VerificationResult(BaseModel):
    is_valid: bool
    issues: List[str] = Field(default_factory=list)
    needs_revision: bool
    revision_guidance: str = Field(default="")
    logical_consistency_score: float = Field(default=1.0, ge=0.0, le=1.0)


class AlternativePath(BaseModel):
    description: str
    trade_off: str


class Explanation(BaseModel):
    summary: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    assumptions: List[str] = Field(default_factory=list)
    alternative_paths: List[AlternativePath] = Field(default_factory=list)
    key_insights: List[str] = Field(default_factory=list)


# ── API Request / Response ─────────────────────────────────────────────────────

class ReasoningRequest(BaseModel):
    problem: str = Field(..., min_length=5, description="The problem to reason about")


class ReasoningResponse(BaseModel):
    problem: str
    subtasks: List[SubTask]
    reasoning_steps: List[ReasoningStep]
    verification: VerificationResult
    explanation: Explanation
    final_answer: str
    iterations: int
    model_used: str
    session_id: str


class HealthResponse(BaseModel):
    status: str
    ollama_connected: bool
    model_available: bool
    model: str
    memory_entries: int


class HistoryItem(BaseModel):
    session_id: str
    problem: str
    final_answer: str
    confidence: float
    timestamp: str


class HistoryResponse(BaseModel):
    items: List[HistoryItem]
    total: int
