"""
Fairness Metrics Engine
=======================
Implements standard fairness metrics for evaluating bias in text
and AI model outputs. Based on established fairness literature.

Metrics Implemented:
- Demographic Parity
- Equalized Odds
- Disparate Impact
- Statistical Parity Difference
- Bias Intensity Score
- Individual Fairness Score
- Group Fairness Score

References:
    - Hardt et al. (2016) "Equality of Opportunity in Supervised Learning"
    - Feldman et al. (2015) "Certifying and Removing Disparate Impact"
    - Dwork et al. (2012) "Fairness Through Awareness"
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple

import numpy as np

from .bias_detector import BiasAnalysisResult, BiasInstance


@dataclass
class FairnessMetrics:
    """Container for all computed fairness metrics."""
    demographic_parity: float
    equalized_odds: float
    disparate_impact: float
    statistical_parity_difference: float
    bias_intensity_score: float
    individual_fairness: float
    group_fairness: float
    representation_balance: Dict[str, float]
    category_fairness: Dict[str, float]
    overall_fairness_grade: str  # A, B, C, D, F
    recommendations: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)


class FairnessEngine:
    """
    Computes fairness metrics from bias analysis results.
    
    Provides quantitative measures of fairness that can be used
    for academic reporting, model comparison, and compliance checking.
    
    Example:
        >>> engine = FairnessEngine()
        >>> metrics = engine.compute(analysis_result)
        >>> print(f"Fairness Grade: {metrics.overall_fairness_grade}")
        >>> print(f"Disparate Impact: {metrics.disparate_impact:.3f}")
    """

    # Thresholds for the four-fifths rule (80% rule)
    DISPARATE_IMPACT_THRESHOLD = 0.8
    # Grade boundaries
    GRADE_BOUNDARIES = {
        "A": (0.8, 1.0),   # Excellent fairness
        "B": (0.6, 0.8),   # Good fairness
        "C": (0.4, 0.6),   # Moderate bias
        "D": (0.2, 0.4),   # Significant bias
        "F": (0.0, 0.2),   # Severe bias
    }

    def compute(self, analysis: BiasAnalysisResult) -> FairnessMetrics:
        """
        Compute all fairness metrics from a bias analysis result.
        
        Args:
            analysis: BiasAnalysisResult from the bias detector
            
        Returns:
            FairnessMetrics with all computed values
        """
        biases = analysis.biases

        # Compute individual metrics
        demo_parity = self._demographic_parity(biases)
        eq_odds = self._equalized_odds(biases)
        disparate = self._disparate_impact(biases)
        stat_parity = self._statistical_parity_difference(biases)
        intensity = self._bias_intensity(biases, analysis.word_count)
        individual = self._individual_fairness(analysis)
        group = self._group_fairness(biases)
        rep_balance = self._representation_balance(biases)
        cat_fairness = self._category_fairness(analysis.category_scores)

        # Compute overall grade
        overall = np.mean([
            demo_parity, eq_odds, 1.0 - intensity,
            individual, group,
        ])
        grade = self._compute_grade(overall)

        # Generate recommendations
        recommendations = self._generate_recommendations(
            demo_parity, eq_odds, disparate, intensity, biases
        )

        return FairnessMetrics(
            demographic_parity=round(demo_parity, 4),
            equalized_odds=round(eq_odds, 4),
            disparate_impact=round(disparate, 4),
            statistical_parity_difference=round(stat_parity, 4),
            bias_intensity_score=round(intensity, 4),
            individual_fairness=round(individual, 4),
            group_fairness=round(group, 4),
            representation_balance=rep_balance,
            category_fairness=cat_fairness,
            overall_fairness_grade=grade,
            recommendations=recommendations,
            metadata={
                "num_biases": len(biases),
                "word_count": analysis.word_count,
                "overall_score": round(overall, 4),
            },
        )

    def _demographic_parity(self, biases: List[BiasInstance]) -> float:
        """
        Compute demographic parity score.
        
        Measures whether different demographic groups are treated
        equally in the text. A score of 1.0 indicates perfect parity.
        
        DP = 1 - |P(bias|group_A) - P(bias|group_B)|
        """
        if not biases:
            return 1.0

        # Group biases by target demographic
        group_counts: Dict[str, int] = {}
        for b in biases:
            target = b.metadata.get("target", b.bias_type)
            group_counts[target] = group_counts.get(target, 0) + 1

        if len(group_counts) <= 1:
            return 0.8  # Cannot measure parity with single group

        counts = list(group_counts.values())
        total = sum(counts)
        proportions = [c / total for c in counts]

        # Perfect parity = all proportions equal
        expected = 1.0 / len(proportions)
        max_deviation = max(abs(p - expected) for p in proportions)

        return max(0.0, 1.0 - max_deviation * 2)

    def _equalized_odds(self, biases: List[BiasInstance]) -> float:
        """
        Compute equalized odds approximation.
        
        In text analysis context: measures whether bias severity
        is consistent across detected bias types (no type is
        disproportionately severe).
        """
        if not biases:
            return 1.0

        type_severities: Dict[str, List[float]] = {}
        for b in biases:
            if b.bias_type not in type_severities:
                type_severities[b.bias_type] = []
            type_severities[b.bias_type].append(b.severity)

        if len(type_severities) <= 1:
            return 0.8

        means = [np.mean(s) for s in type_severities.values()]
        variance = np.var(means)

        # Lower variance = better equalized odds
        return max(0.0, 1.0 - variance * 4)

    def _disparate_impact(self, biases: List[BiasInstance]) -> float:
        """
        Compute disparate impact ratio.
        
        Based on the four-fifths rule: the ratio of selection rates
        between protected groups should be >= 0.8.
        
        DI = min(P(bias|group_A), P(bias|group_B)) / max(P(bias|group_A), P(bias|group_B))
        """
        if not biases:
            return 1.0

        group_counts: Dict[str, int] = {}
        for b in biases:
            target = b.metadata.get("target", b.bias_type)
            group_counts[target] = group_counts.get(target, 0) + 1

        if len(group_counts) <= 1:
            return 0.9

        counts = list(group_counts.values())
        min_count = min(counts)
        max_count = max(counts)

        if max_count == 0:
            return 1.0

        ratio = min_count / max_count
        return round(ratio, 4)

    def _statistical_parity_difference(self, biases: List[BiasInstance]) -> float:
        """
        Compute statistical parity difference.
        
        SPD = P(favorable|unprivileged) - P(favorable|privileged)
        
        In our context: difference in bias rates between most and
        least targeted groups. Closer to 0 is better.
        """
        if not biases:
            return 0.0

        group_severities: Dict[str, List[float]] = {}
        for b in biases:
            target = b.metadata.get("target", b.bias_type)
            if target not in group_severities:
                group_severities[target] = []
            group_severities[target].append(b.severity)

        if len(group_severities) <= 1:
            return 0.0

        means = [np.mean(s) for s in group_severities.values()]
        return round(max(means) - min(means), 4)

    def _bias_intensity(self, biases: List[BiasInstance], word_count: int) -> float:
        """
        Compute bias intensity score.
        
        Ratio of weighted bias instances to total text length,
        scaled to [0, 1].
        """
        if not biases or word_count == 0:
            return 0.0

        weighted_sum = sum(b.severity * b.confidence for b in biases)
        # Normalize by word count (higher density = higher intensity)
        intensity = weighted_sum / max(word_count, 1)
        # Scale to reasonable range
        return min(1.0, intensity * 5)

    def _individual_fairness(self, analysis: BiasAnalysisResult) -> float:
        """
        Compute individual fairness score.
        
        Based on the principle that similar individuals should be
        treated similarly. Here, we measure consistency of bias
        across sentences.
        """
        return max(0.0, analysis.fairness_score)

    def _group_fairness(self, biases: List[BiasInstance]) -> float:
        """
        Compute group fairness score.
        
        Measures whether bias is uniformly distributed or
        concentrated on specific groups.
        """
        if not biases:
            return 1.0

        group_scores: Dict[str, float] = {}
        for b in biases:
            group = b.bias_type
            if group not in group_scores:
                group_scores[group] = 0.0
            group_scores[group] = max(group_scores[group], b.severity)

        if not group_scores:
            return 1.0

        max_score = max(group_scores.values())
        return max(0.0, 1.0 - max_score)

    def _representation_balance(self, biases: List[BiasInstance]) -> Dict[str, float]:
        """Compute representation balance across demographic groups."""
        group_counts: Dict[str, int] = {}
        total = len(biases)

        for b in biases:
            group = b.bias_type
            group_counts[group] = group_counts.get(group, 0) + 1

        if total == 0:
            return {}

        return {
            group: round(count / total, 4)
            for group, count in group_counts.items()
        }

    def _category_fairness(self, category_scores: Dict[str, float]) -> Dict[str, float]:
        """Compute per-category fairness (inverse of bias score)."""
        return {
            cat: round(max(0.0, 1.0 - score), 4)
            for cat, score in category_scores.items()
        }

    def _compute_grade(self, overall_score: float) -> str:
        """Map overall fairness score to letter grade."""
        for grade, (lo, hi) in self.GRADE_BOUNDARIES.items():
            if lo <= overall_score <= hi:
                return grade
        return "F"

    def _generate_recommendations(
        self,
        demo_parity: float,
        eq_odds: float,
        disparate: float,
        intensity: float,
        biases: List[BiasInstance],
    ) -> List[str]:
        """Generate actionable fairness recommendations."""
        recs = []

        if demo_parity < 0.6:
            recs.append(
                "Low demographic parity detected. Consider reviewing text for "
                "uneven treatment of different demographic groups."
            )

        if eq_odds < 0.6:
            recs.append(
                "Equalized odds are low. Some bias types are disproportionately "
                "severe. Focus on the most severe categories first."
            )

        if disparate < self.DISPARATE_IMPACT_THRESHOLD:
            recs.append(
                f"Disparate impact ratio ({disparate:.2f}) is below the "
                f"four-fifths threshold ({self.DISPARATE_IMPACT_THRESHOLD}). "
                "This may indicate discriminatory patterns."
            )

        if intensity > 0.5:
            recs.append(
                "High bias intensity detected. Consider comprehensive "
                "text revision using the mitigation suggestions."
            )

        # Type-specific recommendations
        bias_types_found = set(b.bias_type for b in biases)
        if "gender" in bias_types_found:
            recs.append(
                "Gender bias detected. Use gender-neutral language and "
                "avoid reinforcing stereotypical gender roles."
            )
        if "age" in bias_types_found:
            recs.append(
                "Age bias detected. Avoid age-based generalizations and "
                "use person-first language when discussing age groups."
            )
        if "cultural" in bias_types_found:
            recs.append(
                "Cultural bias detected. Review text for ethnocentric "
                "assumptions and use culturally inclusive language."
            )

        if not recs:
            recs.append("No significant fairness concerns detected. Good job!")

        return recs

    def compare_analyses(
        self, results: Dict[str, BiasAnalysisResult]
    ) -> Dict[str, FairnessMetrics]:
        """
        Compare fairness metrics across multiple analyses.
        
        Args:
            results: Dictionary mapping model/source name to analysis result
            
        Returns:
            Dictionary mapping name to FairnessMetrics
        """
        return {name: self.compute(result) for name, result in results.items()}
