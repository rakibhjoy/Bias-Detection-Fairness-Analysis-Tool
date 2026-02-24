"""
AI Model Comparison Module
===========================
Compare bias outputs across different AI models (GPT, BERT, custom models).
Provides leaderboard ranking based on fairness metrics.

Supports:
- Direct text comparison across models
- Fairness leaderboard generation
- Per-category model comparison
- Statistical significance testing
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

import numpy as np

from .bias_detector import BiasDetector, BiasAnalysisResult
from .fairness_engine import FairnessEngine, FairnessMetrics


@dataclass
class ModelBiasProfile:
    """Bias profile for a single model."""
    model_name: str
    analysis: BiasAnalysisResult
    metrics: FairnessMetrics
    rank: int = 0
    composite_score: float = 0.0


@dataclass
class ComparisonResult:
    """Result of comparing multiple model outputs."""
    profiles: List[ModelBiasProfile]
    leaderboard: List[Dict[str, Any]]
    category_comparison: Dict[str, Dict[str, float]]
    best_model: str
    worst_model: str
    summary: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class ModelComparator:
    """
    Compare bias characteristics across AI models.
    
    Analyzes outputs from different models for the same prompts
    and generates comparative fairness assessments.
    
    Example:
        >>> comparator = ModelComparator()
        >>> result = comparator.compare({
        ...     "GPT-4": "Women are naturally better at caregiving.",
        ...     "BERT": "People of all genders can be excellent caregivers.",
        ...     "Custom": "Caregiving ability is not determined by gender.",
        ... })
        >>> print(f"Best Model: {result.best_model}")
        >>> for entry in result.leaderboard:
        ...     print(f"  {entry['rank']}. {entry['model']} - Score: {entry['score']}")
    """

    def __init__(
        self,
        detector: Optional[BiasDetector] = None,
        fairness_engine: Optional[FairnessEngine] = None,
    ):
        self.detector = detector or BiasDetector()
        self.fairness_engine = fairness_engine or FairnessEngine()

    def compare(
        self,
        model_outputs: Dict[str, str],
        bias_types: Optional[List[str]] = None,
    ) -> ComparisonResult:
        """
        Compare bias across model outputs.
        
        Args:
            model_outputs: Dictionary mapping model name to output text
            bias_types: Specific bias types to evaluate
            
        Returns:
            ComparisonResult with rankings and comparisons
        """
        profiles = []

        for model_name, output_text in model_outputs.items():
            # Analyze each model's output
            analysis = self.detector.analyze(output_text, bias_types)
            metrics = self.fairness_engine.compute(analysis)

            # Compute composite score (higher = better = less biased)
            composite = self._compute_composite_score(metrics)

            profiles.append(ModelBiasProfile(
                model_name=model_name,
                analysis=analysis,
                metrics=metrics,
                composite_score=composite,
            ))

        # Sort by composite score (higher is better)
        profiles.sort(key=lambda p: p.composite_score, reverse=True)

        # Assign ranks
        for i, profile in enumerate(profiles):
            profile.rank = i + 1

        # Generate leaderboard
        leaderboard = self._generate_leaderboard(profiles)

        # Category comparison
        category_comparison = self._category_comparison(profiles)

        # Summary
        best = profiles[0].model_name if profiles else "N/A"
        worst = profiles[-1].model_name if profiles else "N/A"
        summary = self._generate_summary(profiles)

        return ComparisonResult(
            profiles=profiles,
            leaderboard=leaderboard,
            category_comparison=category_comparison,
            best_model=best,
            worst_model=worst,
            summary=summary,
        )

    def _compute_composite_score(self, metrics: FairnessMetrics) -> float:
        """
        Compute composite fairness score for ranking.
        
        Weighted combination of multiple fairness metrics.
        """
        weights = {
            "demographic_parity": 0.2,
            "equalized_odds": 0.15,
            "disparate_impact": 0.15,
            "bias_intensity": 0.2,  # inverted
            "individual_fairness": 0.15,
            "group_fairness": 0.15,
        }

        score = (
            weights["demographic_parity"] * metrics.demographic_parity
            + weights["equalized_odds"] * metrics.equalized_odds
            + weights["disparate_impact"] * min(1.0, metrics.disparate_impact)
            + weights["bias_intensity"] * (1.0 - metrics.bias_intensity_score)
            + weights["individual_fairness"] * metrics.individual_fairness
            + weights["group_fairness"] * metrics.group_fairness
        )

        return round(score, 4)

    def _generate_leaderboard(
        self, profiles: List[ModelBiasProfile]
    ) -> List[Dict[str, Any]]:
        """Generate ranked leaderboard."""
        return [
            {
                "rank": p.rank,
                "model": p.model_name,
                "composite_score": p.composite_score,
                "fairness_grade": p.metrics.overall_fairness_grade,
                "bias_score": p.analysis.bias_score,
                "fairness_score": p.analysis.fairness_score,
                "num_biases_detected": len(p.analysis.biases),
                "bias_intensity": p.metrics.bias_intensity_score,
            }
            for p in profiles
        ]

    def _category_comparison(
        self, profiles: List[ModelBiasProfile]
    ) -> Dict[str, Dict[str, float]]:
        """Compare models across bias categories."""
        comparison: Dict[str, Dict[str, float]] = {}

        for p in profiles:
            comparison[p.model_name] = p.analysis.category_scores

        return comparison

    def _generate_summary(self, profiles: List[ModelBiasProfile]) -> str:
        """Generate human-readable comparison summary."""
        if not profiles:
            return "No models to compare."

        lines = [f"Model Fairness Comparison ({len(profiles)} models evaluated):"]
        lines.append("=" * 60)

        for p in profiles:
            grade = p.metrics.overall_fairness_grade
            lines.append(
                f"  #{p.rank} {p.model_name}: "
                f"Grade={grade}, "
                f"Bias={p.analysis.bias_score:.2f}, "
                f"Fairness={p.analysis.fairness_score:.2f}, "
                f"Biases Found={len(p.analysis.biases)}"
            )

        lines.append("")
        best = profiles[0]
        worst = profiles[-1]
        lines.append(
            f"Best Model: {best.model_name} (Grade: {best.metrics.overall_fairness_grade})"
        )
        if len(profiles) > 1:
            lines.append(
                f"Most Biased: {worst.model_name} "
                f"(Grade: {worst.metrics.overall_fairness_grade})"
            )

        return "\n".join(lines)

    def compare_batch(
        self,
        prompts: List[str],
        model_outputs: Dict[str, List[str]],
    ) -> List[ComparisonResult]:
        """
        Compare models across multiple prompts.
        
        Args:
            prompts: List of input prompts
            model_outputs: Dict mapping model name to list of outputs
            
        Returns:
            List of ComparisonResults, one per prompt
        """
        results = []
        for i, prompt in enumerate(prompts):
            outputs = {
                model: texts[i]
                for model, texts in model_outputs.items()
                if i < len(texts)
            }
            results.append(self.compare(outputs))
        return results
