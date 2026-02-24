"""
Pydantic schemas for API request/response validation.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from datetime import datetime


# =============================================================================
# Authentication Schemas
# =============================================================================

class UserCreate(BaseModel):
    """User registration request."""
    username: str = Field(..., min_length=3, max_length=50)
    email: str = Field(..., min_length=5, max_length=100)
    password: str = Field(..., min_length=6, max_length=100)
    full_name: Optional[str] = None


class UserLogin(BaseModel):
    """User login request."""
    username: str
    password: str


class UserResponse(BaseModel):
    """User info response."""
    id: int
    username: str
    email: str
    full_name: Optional[str] = None
    is_active: bool = True
    created_at: Optional[str] = None

    class Config:
        from_attributes = True


class TokenResponse(BaseModel):
    """JWT token response."""
    access_token: str
    token_type: str = "bearer"
    expires_in: int


# =============================================================================
# Bias Analysis Schemas
# =============================================================================

class AnalyzeRequest(BaseModel):
    """Bias analysis request."""
    text: str = Field(..., min_length=1, max_length=50000)
    bias_types: Optional[List[str]] = None
    threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    methods: Optional[List[str]] = Field(default=["lexicon"])
    include_mitigation: bool = False


class BatchAnalyzeRequest(BaseModel):
    """Batch analysis request."""
    texts: List[str] = Field(..., min_length=1, max_length=100)
    bias_types: Optional[List[str]] = None
    threshold: float = Field(default=0.3, ge=0.0, le=1.0)


class BiasInstanceResponse(BaseModel):
    """Single bias instance in response."""
    text_span: str
    bias_type: str
    severity: float
    confidence: float
    start_pos: int
    end_pos: int
    explanation: str
    neutral_alternative: str
    detection_method: str


class AnalysisResponse(BaseModel):
    """Bias analysis response."""
    original_text: str
    bias_score: float
    fairness_score: float
    toxicity_score: float
    stereotype_strength: float
    biases: List[BiasInstanceResponse]
    bias_counts: Dict[str, int]
    category_scores: Dict[str, float]
    detection_methods_used: List[str]
    word_count: int
    sentence_count: int
    processing_time_ms: float


# =============================================================================
# Fairness Metrics Schemas
# =============================================================================

class FairnessMetricsResponse(BaseModel):
    """Fairness metrics response."""
    demographic_parity: float
    equalized_odds: float
    disparate_impact: float
    statistical_parity_difference: float
    bias_intensity_score: float
    individual_fairness: float
    group_fairness: float
    representation_balance: Dict[str, float]
    category_fairness: Dict[str, float]
    overall_fairness_grade: str
    recommendations: List[str]


# =============================================================================
# Mitigation Schemas
# =============================================================================

class MitigateRequest(BaseModel):
    """Bias mitigation request."""
    text: str = Field(..., min_length=1, max_length=50000)
    auto_rewrite: bool = True


class MitigationSuggestionResponse(BaseModel):
    """Single mitigation suggestion."""
    original_span: str
    suggested_replacement: str
    bias_type: str
    explanation: str
    confidence: float
    technique: str


class MitigationResponse(BaseModel):
    """Mitigation result response."""
    original_text: str
    rewritten_text: str
    suggestions: List[MitigationSuggestionResponse]
    debiasing_techniques: List[Dict[str, str]]
    prompt_engineering_fixes: List[str]
    fairness_improvements: Dict[str, float]


# =============================================================================
# Model Comparison Schemas
# =============================================================================

class CompareRequest(BaseModel):
    """Model comparison request."""
    model_outputs: Dict[str, str] = Field(
        ...,
        description="Dict mapping model name to output text",
        min_length=2,
    )
    bias_types: Optional[List[str]] = None


class LeaderboardEntry(BaseModel):
    """Single leaderboard entry."""
    rank: int
    model: str
    composite_score: float
    fairness_grade: str
    bias_score: float
    fairness_score: float
    num_biases_detected: int
    bias_intensity: float


class CompareResponse(BaseModel):
    """Model comparison response."""
    leaderboard: List[LeaderboardEntry]
    category_comparison: Dict[str, Dict[str, float]]
    best_model: str
    worst_model: str
    summary: str


# =============================================================================
# Report Schemas
# =============================================================================

class ReportRequest(BaseModel):
    """Report generation request."""
    text: str = Field(..., min_length=1, max_length=50000)
    format: str = Field(default="pdf", pattern="^(pdf|latex|txt)$")
    title: str = Field(default="Bias Analysis Report")
    author: str = Field(default="Bias Detection Tool")


class ReportResponse(BaseModel):
    """Report generation response."""
    filepath: str
    format: str
    generated_at: str


# =============================================================================
# Dataset Schemas
# =============================================================================

class DatasetUploadResponse(BaseModel):
    """Dataset upload response."""
    entries_added: int
    total_entries: int
    bias_rate: float


class DatasetExportRequest(BaseModel):
    """Dataset export request."""
    format: str = Field(default="csv", pattern="^(csv|json|jsonl)$")
    filename: Optional[str] = None


class DatasetStatsResponse(BaseModel):
    """Dataset statistics response."""
    total_entries: int
    biased_entries: int
    unbiased_entries: int
    bias_rate: float
    avg_bias_score: float
    bias_type_distribution: Dict[str, int]
    severity_distribution: Dict[str, int]
    avg_text_length: float
    sources: List[str]


# =============================================================================
# Health Check
# =============================================================================

class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    timestamp: str
    models_loaded: Dict[str, bool]
