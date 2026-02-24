"""
FastAPI Application - Bias Detection & Fairness Analysis Tool
==============================================================
Main API entry point with all routes, middleware, and event handlers.
"""

import os
import time
import json
import tempfile
from datetime import datetime
from typing import List, Optional
from dataclasses import asdict

from fastapi import (
    FastAPI, HTTPException, Depends, UploadFile, File,
    Header, Query, status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from ..config import settings
from ..core.bias_detector import BiasDetector
from ..core.fairness_engine import FairnessEngine
from ..core.mitigation_engine import MitigationEngine
from ..core.model_comparator import ModelComparator
from ..core.dataset_builder import DatasetBuilder
from ..core.report_generator import ReportGenerator
from .schemas import (
    AnalyzeRequest, AnalysisResponse, BiasInstanceResponse,
    BatchAnalyzeRequest,
    FairnessMetricsResponse,
    MitigateRequest, MitigationResponse, MitigationSuggestionResponse,
    CompareRequest, CompareResponse, LeaderboardEntry,
    ReportRequest, ReportResponse,
    DatasetUploadResponse, DatasetExportRequest, DatasetStatsResponse,
    UserCreate, UserLogin, UserResponse, TokenResponse,
    HealthResponse,
)
from .auth import hash_password, verify_password, create_access_token, decode_access_token


# =============================================================================
# Application Setup
# =============================================================================

app = FastAPI(
    title="Bias Detection & Fairness Analysis API",
    description=(
        "Research-grade API for detecting gender, age, and cultural bias "
        "in text and AI-generated outputs. Provides fairness metrics, "
        "bias mitigation, model comparison, and academic report generation."
    ),
    version=settings.app_version,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Serve frontend dashboard ---
from pathlib import Path as _Path
_frontend_dir = _Path(__file__).resolve().parent.parent.parent / "frontend"
if _frontend_dir.is_dir():
    app.mount("/dashboard", StaticFiles(directory=str(_frontend_dir), html=True), name="frontend")

# --- Global instances ---
detector = BiasDetector(methods=["lexicon"])
fairness_engine = FairnessEngine()
mitigation_engine = MitigationEngine()
model_comparator = ModelComparator(detector=detector, fairness_engine=fairness_engine)
dataset_builder = DatasetBuilder(detector=detector)
report_generator = ReportGenerator(output_dir=settings.report_output_dir)

# In-memory user store (replace with DB in production)
users_db: dict = {}
analysis_history: List[dict] = []


# =============================================================================
# Lifecycle Events
# =============================================================================

@app.on_event("startup")
async def startup_event():
    """Initialize resources on startup."""
    os.makedirs(settings.report_output_dir, exist_ok=True)
    os.makedirs(settings.dataset_output_dir, exist_ok=True)

    # Initialize database (optional)
    try:
        from ..database.models import init_database
        await init_database()
    except Exception as e:
        print(f"Database init skipped: {e}")


# =============================================================================
# Helper: Authentication Dependency
# =============================================================================

async def get_current_user(authorization: Optional[str] = Header(None)):
    """Extract current user from JWT token (optional auth)."""
    if not authorization:
        return None
    try:
        scheme, token = authorization.split(" ", 1)
        if scheme.lower() != "bearer":
            return None
        payload = decode_access_token(token)
        if payload and "sub" in payload:
            return payload["sub"]
    except Exception:
        pass
    return None


# =============================================================================
# Health Check
# =============================================================================

@app.get("/", tags=["Health"])
async def root():
    """API root."""
    return {
        "message": "Bias Detection & Fairness Analysis API",
        "version": settings.app_version,
        "docs": "/docs",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """System health check."""
    return HealthResponse(
        status="healthy",
        version=settings.app_version,
        timestamp=datetime.now().isoformat(),
        models_loaded={
            "lexicon": True,
            "transformer": detector._transformer_pipeline is not None,
            "zero_shot": detector._zero_shot_pipeline is not None,
        },
    )


# =============================================================================
# Authentication Routes
# =============================================================================

@app.post("/api/v1/auth/register", response_model=UserResponse, tags=["Authentication"])
async def register(user_data: UserCreate):
    """Register a new user."""
    if user_data.username in users_db:
        raise HTTPException(status_code=400, detail="Username already exists")

    users_db[user_data.username] = {
        "id": len(users_db) + 1,
        "username": user_data.username,
        "email": user_data.email,
        "hashed_password": hash_password(user_data.password),
        "full_name": user_data.full_name,
        "is_active": True,
        "created_at": datetime.now().isoformat(),
    }

    return UserResponse(
        id=users_db[user_data.username]["id"],
        username=user_data.username,
        email=user_data.email,
        full_name=user_data.full_name,
        is_active=True,
        created_at=users_db[user_data.username]["created_at"],
    )


@app.post("/api/v1/auth/login", response_model=TokenResponse, tags=["Authentication"])
async def login(credentials: UserLogin):
    """Authenticate user and return JWT token."""
    user = users_db.get(credentials.username)
    if not user or not verify_password(credentials.password, user["hashed_password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
        )

    token = create_access_token(data={"sub": credentials.username})
    return TokenResponse(
        access_token=token,
        token_type="bearer",
        expires_in=settings.access_token_expire_minutes * 60,
    )


# =============================================================================
# Bias Analysis Routes
# =============================================================================

@app.post("/api/v1/analyze", response_model=AnalysisResponse, tags=["Bias Analysis"])
async def analyze_text(
    request: AnalyzeRequest,
    current_user: Optional[str] = Depends(get_current_user),
):
    """
    Analyze text for bias.
    
    Detects gender, age, cultural, religious, and socioeconomic bias
    using lexicon-based, transformer-based, and zero-shot methods.
    """
    try:
        result = detector.analyze(
            text=request.text,
            bias_types=request.bias_types,
            threshold=request.threshold,
        )

        # Store in history
        analysis_history.append({
            "user": current_user,
            "text_preview": request.text[:100],
            "bias_score": result.bias_score,
            "timestamp": datetime.now().isoformat(),
        })

        response = AnalysisResponse(
            original_text=result.original_text,
            bias_score=result.bias_score,
            fairness_score=result.fairness_score,
            toxicity_score=result.toxicity_score,
            stereotype_strength=result.stereotype_strength,
            biases=[
                BiasInstanceResponse(
                    text_span=b.text_span,
                    bias_type=b.bias_type,
                    severity=b.severity,
                    confidence=b.confidence,
                    start_pos=b.start_pos,
                    end_pos=b.end_pos,
                    explanation=b.explanation,
                    neutral_alternative=b.neutral_alternative,
                    detection_method=b.detection_method,
                )
                for b in result.biases
            ],
            bias_counts=result.bias_counts,
            category_scores=result.category_scores,
            detection_methods_used=result.detection_methods_used,
            word_count=result.word_count,
            sentence_count=result.sentence_count,
            processing_time_ms=result.processing_time_ms,
        )

        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/analyze/batch", tags=["Bias Analysis"])
async def analyze_batch(request: BatchAnalyzeRequest):
    """Analyze multiple texts in batch."""
    results = detector.analyze_batch(
        texts=request.texts,
        bias_types=request.bias_types,
        threshold=request.threshold,
    )
    return [
        {
            "text_preview": r.original_text[:100],
            "bias_score": r.bias_score,
            "fairness_score": r.fairness_score,
            "num_biases": len(r.biases),
            "bias_counts": r.bias_counts,
        }
        for r in results
    ]


@app.post("/api/v1/analyze/dataset", tags=["Bias Analysis"])
async def analyze_dataset(file: UploadFile = File(...)):
    """Upload and analyze a dataset file (CSV, JSON, TXT)."""
    # Save uploaded file temporarily
    suffix = os.path.splitext(file.filename or ".txt")[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        entries = dataset_builder.load_texts_from_file(tmp_path, source=file.filename)
        stats = dataset_builder.get_statistics()

        return DatasetUploadResponse(
            entries_added=len(entries),
            total_entries=stats.total_entries,
            bias_rate=stats.bias_rate,
        )
    finally:
        os.unlink(tmp_path)


# =============================================================================
# Fairness Metrics Routes
# =============================================================================

@app.post("/api/v1/metrics", response_model=FairnessMetricsResponse, tags=["Fairness Metrics"])
async def compute_metrics(request: AnalyzeRequest):
    """Compute fairness metrics for input text."""
    result = detector.analyze(
        text=request.text,
        bias_types=request.bias_types,
        threshold=request.threshold,
    )
    metrics = fairness_engine.compute(result)

    return FairnessMetricsResponse(
        demographic_parity=metrics.demographic_parity,
        equalized_odds=metrics.equalized_odds,
        disparate_impact=metrics.disparate_impact,
        statistical_parity_difference=metrics.statistical_parity_difference,
        bias_intensity_score=metrics.bias_intensity_score,
        individual_fairness=metrics.individual_fairness,
        group_fairness=metrics.group_fairness,
        representation_balance=metrics.representation_balance,
        category_fairness=metrics.category_fairness,
        overall_fairness_grade=metrics.overall_fairness_grade,
        recommendations=metrics.recommendations,
    )


# =============================================================================
# Mitigation Routes
# =============================================================================

@app.post("/api/v1/mitigate", response_model=MitigationResponse, tags=["Bias Mitigation"])
async def mitigate_bias(request: MitigateRequest):
    """Get bias mitigation suggestions and rewritten text."""
    analysis = detector.analyze(request.text)
    result = mitigation_engine.mitigate(
        text=request.text,
        analysis=analysis,
        auto_rewrite=request.auto_rewrite,
    )

    return MitigationResponse(
        original_text=result.original_text,
        rewritten_text=result.rewritten_text,
        suggestions=[
            MitigationSuggestionResponse(
                original_span=s.original_span,
                suggested_replacement=s.suggested_replacement,
                bias_type=s.bias_type,
                explanation=s.explanation,
                confidence=s.confidence,
                technique=s.technique,
            )
            for s in result.suggestions
        ],
        debiasing_techniques=result.debiasing_techniques,
        prompt_engineering_fixes=result.prompt_engineering_fixes,
        fairness_improvements=result.fairness_improvements,
    )


# =============================================================================
# Model Comparison Routes
# =============================================================================

@app.post("/api/v1/compare", response_model=CompareResponse, tags=["Model Comparison"])
async def compare_models(request: CompareRequest):
    """Compare bias across model outputs."""
    result = model_comparator.compare(
        model_outputs=request.model_outputs,
        bias_types=request.bias_types,
    )

    return CompareResponse(
        leaderboard=[
            LeaderboardEntry(**entry)
            for entry in result.leaderboard
        ],
        category_comparison=result.category_comparison,
        best_model=result.best_model,
        worst_model=result.worst_model,
        summary=result.summary,
    )


# =============================================================================
# Report Generation Routes
# =============================================================================

@app.post("/api/v1/report/generate", response_model=ReportResponse, tags=["Reports"])
async def generate_report(request: ReportRequest):
    """Generate a bias analysis report."""
    analysis = detector.analyze(request.text)
    metrics = fairness_engine.compute(analysis)

    if request.format == "pdf":
        filepath = report_generator.generate_pdf(
            analysis, metrics,
            title=request.title,
            author=request.author,
        )
    elif request.format == "latex":
        filepath = report_generator.generate_latex(analysis, metrics)
    else:
        filepath = report_generator._generate_text_report(
            analysis, metrics, "report.txt"
        )

    return ReportResponse(
        filepath=filepath,
        format=request.format,
        generated_at=datetime.now().isoformat(),
    )


@app.get("/api/v1/report/download/{filename}", tags=["Reports"])
async def download_report(filename: str):
    """Download a generated report."""
    filepath = os.path.join(settings.report_output_dir, filename)
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Report not found")
    return FileResponse(filepath, filename=filename)


# =============================================================================
# Dataset Routes
# =============================================================================

@app.get("/api/v1/dataset/stats", response_model=DatasetStatsResponse, tags=["Dataset"])
async def dataset_statistics():
    """Get current dataset statistics."""
    stats = dataset_builder.get_statistics()
    return DatasetStatsResponse(
        total_entries=stats.total_entries,
        biased_entries=stats.biased_entries,
        unbiased_entries=stats.unbiased_entries,
        bias_rate=stats.bias_rate,
        avg_bias_score=stats.avg_bias_score,
        bias_type_distribution=stats.bias_type_distribution,
        severity_distribution=stats.severity_distribution,
        avg_text_length=stats.avg_text_length,
        sources=stats.sources,
    )


@app.post("/api/v1/dataset/export", tags=["Dataset"])
async def export_dataset(request: DatasetExportRequest):
    """Export the current dataset."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = request.filename or f"bias_dataset_{timestamp}"

    if request.format == "csv":
        filepath = dataset_builder.export_csv(
            os.path.join(settings.dataset_output_dir, f"{filename}.csv")
        )
    elif request.format == "json":
        filepath = dataset_builder.export_json(
            os.path.join(settings.dataset_output_dir, f"{filename}.json")
        )
    else:
        filepath = dataset_builder.export_jsonl(
            os.path.join(settings.dataset_output_dir, f"{filename}.jsonl")
        )

    return {"filepath": filepath, "format": request.format}


# =============================================================================
# Analysis History
# =============================================================================

@app.get("/api/v1/history", tags=["History"])
async def get_history(
    limit: int = Query(default=50, ge=1, le=500),
    current_user: Optional[str] = Depends(get_current_user),
):
    """Get analysis history."""
    if current_user:
        filtered = [h for h in analysis_history if h.get("user") == current_user]
    else:
        filtered = analysis_history
    return filtered[-limit:]
