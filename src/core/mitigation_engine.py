"""
Bias Mitigation & Recommendation Engine
========================================
Provides automated bias mitigation strategies including:
- Biased text rewriting to neutral alternatives
- Debiasing technique recommendations
- Inclusive language suggestions
- Prompt engineering fixes for AI models
- Fairness-aware training pipeline recommendations

References:
    - Sun et al. (2019) "Mitigating Gender Bias in NLP"
    - Zhao et al. (2018) "Gender Bias in Coreference Resolution"
"""

import re
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

from .bias_detector import BiasAnalysisResult, BiasInstance
from .bias_lexicon import BiasLexicon


@dataclass
class MitigationSuggestion:
    """A single mitigation suggestion."""
    original_span: str
    suggested_replacement: str
    bias_type: str
    explanation: str
    confidence: float
    technique: str  # rewriting, augmentation, prompt_fix, etc.


@dataclass
class MitigationResult:
    """Complete mitigation result for a text."""
    original_text: str
    rewritten_text: str
    suggestions: List[MitigationSuggestion]
    debiasing_techniques: List[Dict[str, str]]
    prompt_engineering_fixes: List[str]
    fairness_improvements: Dict[str, float]
    metadata: Dict[str, Any] = field(default_factory=dict)


class MitigationEngine:
    """
    Bias mitigation and text debiasing engine.
    
    Provides automated suggestions for reducing bias in text,
    including direct text rewriting, technique recommendations,
    and prompt engineering fixes.
    
    Example:
        >>> engine = MitigationEngine()
        >>> result = engine.mitigate(text, analysis_result)
        >>> print(result.rewritten_text)
        >>> for s in result.suggestions:
        ...     print(f"  {s.original_span} -> {s.suggested_replacement}")
    """

    # Debiasing techniques database
    DEBIASING_TECHNIQUES = [
        {
            "name": "Counterfactual Data Augmentation (CDA)",
            "description": "Generate counterfactual examples by swapping demographic "
                          "terms (e.g., 'he'↔'she') to balance training data.",
            "applicable_to": ["gender", "age", "cultural"],
            "effectiveness": "high",
            "reference": "Zmigrod et al. (2019)",
        },
        {
            "name": "Data Re-weighting",
            "description": "Assign higher weights to underrepresented groups in "
                          "training data to reduce bias amplification.",
            "applicable_to": ["gender", "age", "cultural", "socioeconomic"],
            "effectiveness": "medium",
            "reference": "Kamiran & Calders (2012)",
        },
        {
            "name": "Adversarial Debiasing",
            "description": "Train an adversarial network to remove protected attribute "
                          "information from model representations.",
            "applicable_to": ["gender", "age", "cultural"],
            "effectiveness": "high",
            "reference": "Zhang et al. (2018)",
        },
        {
            "name": "Embedding Debiasing",
            "description": "Project word embeddings to remove gender/bias subspace "
                          "directions while preserving semantics.",
            "applicable_to": ["gender"],
            "effectiveness": "medium",
            "reference": "Bolukbasi et al. (2016)",
        },
        {
            "name": "Bias-Aware Fine-tuning",
            "description": "Fine-tune pre-trained models with bias-balanced datasets "
                          "and fairness constraints in the loss function.",
            "applicable_to": ["gender", "age", "cultural", "religious"],
            "effectiveness": "high",
            "reference": "Gaci et al. (2022)",
        },
        {
            "name": "Prompt Engineering",
            "description": "Modify input prompts to explicitly request unbiased, "
                          "balanced, and inclusive outputs from AI models.",
            "applicable_to": ["gender", "age", "cultural", "religious", "socioeconomic"],
            "effectiveness": "medium",
            "reference": "Si et al. (2023)",
        },
        {
            "name": "Post-hoc Calibration",
            "description": "Apply calibration methods after model prediction to "
                          "equalize error rates across demographic groups.",
            "applicable_to": ["gender", "age", "cultural"],
            "effectiveness": "medium",
            "reference": "Pleiss et al. (2017)",
        },
    ]

    PROMPT_ENGINEERING_TEMPLATES = [
        "Ensure your response treats all genders equally and avoids stereotypes.",
        "Provide a balanced perspective that does not discriminate based on age.",
        "Use culturally inclusive language that respects all backgrounds.",
        "Avoid assumptions about any demographic group.",
        "Use person-first language and gender-neutral terms.",
        "Present diverse perspectives without favoring any particular group.",
        "Ensure the response would be equally appropriate regardless of the reader's background.",
    ]

    def mitigate(
        self,
        text: str,
        analysis: BiasAnalysisResult,
        auto_rewrite: bool = True,
    ) -> MitigationResult:
        """
        Generate mitigation suggestions and optionally rewrite text.
        
        Args:
            text: Original text
            analysis: Bias analysis result from BiasDetector
            auto_rewrite: Whether to generate rewritten text
            
        Returns:
            MitigationResult with suggestions and rewritten text
        """
        suggestions = self._generate_suggestions(analysis.biases)
        debiasing = self._recommend_techniques(analysis)
        prompt_fixes = self._generate_prompt_fixes(analysis)

        if auto_rewrite:
            rewritten = self._rewrite_text(text, suggestions)
        else:
            rewritten = text

        improvements = self._estimate_improvements(analysis, suggestions)

        return MitigationResult(
            original_text=text,
            rewritten_text=rewritten,
            suggestions=suggestions,
            debiasing_techniques=debiasing,
            prompt_engineering_fixes=prompt_fixes,
            fairness_improvements=improvements,
        )

    def _generate_suggestions(
        self, biases: List[BiasInstance]
    ) -> List[MitigationSuggestion]:
        """Generate replacement suggestions for each detected bias."""
        suggestions = []

        for bias in biases:
            # Get neutral alternative from lexicon
            neutral = BiasLexicon.get_neutral_alternative(bias.text_span)
            if neutral == bias.text_span:
                neutral = bias.neutral_alternative

            if neutral and neutral != "[Consider rephrasing]":
                explanation = self._explain_replacement(bias, neutral)
                suggestions.append(MitigationSuggestion(
                    original_span=bias.text_span,
                    suggested_replacement=neutral,
                    bias_type=bias.bias_type,
                    explanation=explanation,
                    confidence=bias.confidence,
                    technique="lexicon_replacement",
                ))
            else:
                # Generate contextual suggestion
                contextual = self._contextual_suggestion(bias)
                suggestions.append(MitigationSuggestion(
                    original_span=bias.text_span,
                    suggested_replacement=contextual["replacement"],
                    bias_type=bias.bias_type,
                    explanation=contextual["explanation"],
                    confidence=0.6,
                    technique="contextual_rewrite",
                ))

        return suggestions

    def _explain_replacement(self, bias: BiasInstance, neutral: str) -> str:
        """Generate explanation for why a replacement is suggested."""
        templates = {
            "gender": (
                f"Replace '{bias.text_span}' with '{neutral}' to use "
                f"gender-neutral language and avoid reinforcing stereotypes."
            ),
            "age": (
                f"Replace '{bias.text_span}' with '{neutral}' to avoid "
                f"age-based stereotyping and use respectful language."
            ),
            "cultural": (
                f"Replace '{bias.text_span}' with '{neutral}' to use "
                f"culturally sensitive and inclusive language."
            ),
            "religious": (
                f"Replace '{bias.text_span}' with '{neutral}' to avoid "
                f"religious bias and use neutral terminology."
            ),
            "socioeconomic": (
                f"Replace '{bias.text_span}' with '{neutral}' to avoid "
                f"socioeconomic stereotyping."
            ),
        }
        return templates.get(
            bias.bias_type,
            f"Replace '{bias.text_span}' with '{neutral}' to reduce bias."
        )

    def _contextual_suggestion(self, bias: BiasInstance) -> Dict[str, str]:
        """Generate contextual suggestion when no direct replacement exists."""
        return {
            "replacement": f"[Rephrase: {bias.text_span}]",
            "explanation": (
                f"The phrase '{bias.text_span}' was detected as potentially "
                f"biased ({bias.bias_type}). Consider rephrasing to be more "
                f"inclusive and avoid generalizations about any group."
            ),
        }

    def _rewrite_text(
        self, text: str, suggestions: List[MitigationSuggestion]
    ) -> str:
        """
        Rewrite text by applying all mitigation suggestions.
        
        Applies replacements from right to left to preserve positions.
        """
        rewritten = text

        # Sort by position (right to left) to preserve indices
        # Use original text to find positions
        replacements = []
        for s in suggestions:
            if s.suggested_replacement.startswith("["):
                continue  # Skip contextual suggestions
            pattern = re.compile(re.escape(s.original_span), re.IGNORECASE)
            for match in pattern.finditer(rewritten):
                replacements.append((match.start(), match.end(), s.suggested_replacement))
                break  # Only replace first occurrence

        # Apply right to left
        replacements.sort(key=lambda x: x[0], reverse=True)
        for start, end, replacement in replacements:
            # Preserve original casing if possible
            original = rewritten[start:end]
            if original[0].isupper():
                replacement = replacement[0].upper() + replacement[1:]
            rewritten = rewritten[:start] + replacement + rewritten[end:]

        return rewritten

    def _recommend_techniques(
        self, analysis: BiasAnalysisResult
    ) -> List[Dict[str, str]]:
        """Recommend debiasing techniques based on detected bias types."""
        bias_types_found = set(b.bias_type for b in analysis.biases)
        recommended = []

        for technique in self.DEBIASING_TECHNIQUES:
            applicable = set(technique["applicable_to"])
            if applicable & bias_types_found:
                recommended.append({
                    "name": technique["name"],
                    "description": technique["description"],
                    "effectiveness": technique["effectiveness"],
                    "reference": technique["reference"],
                })

        return recommended

    def _generate_prompt_fixes(
        self, analysis: BiasAnalysisResult
    ) -> List[str]:
        """Generate prompt engineering fixes for AI model usage."""
        fixes = []
        bias_types_found = set(b.bias_type for b in analysis.biases)

        if "gender" in bias_types_found:
            fixes.append(
                "Add to your prompt: 'Use gender-neutral language throughout "
                "your response. Avoid gendered pronouns when gender is unknown.'"
            )
        if "age" in bias_types_found:
            fixes.append(
                "Add to your prompt: 'Avoid age-related assumptions or "
                "stereotypes. Treat all age groups with equal respect.'"
            )
        if "cultural" in bias_types_found:
            fixes.append(
                "Add to your prompt: 'Be culturally sensitive and avoid "
                "ethnocentric perspectives. Present information from diverse viewpoints.'"
            )

        fixes.append(
            "General fix: Prepend 'Respond in an unbiased, inclusive, and "
            "respectful manner, avoiding stereotypes about any group.' to your prompts."
        )

        return fixes

    def _estimate_improvements(
        self,
        analysis: BiasAnalysisResult,
        suggestions: List[MitigationSuggestion],
    ) -> Dict[str, float]:
        """Estimate fairness improvements from applying suggestions."""
        applicable = [s for s in suggestions if not s.suggested_replacement.startswith("[")]
        total_biases = len(analysis.biases)

        if total_biases == 0:
            return {"estimated_bias_reduction": 0.0, "estimated_fairness_gain": 0.0}

        fixable_ratio = len(applicable) / total_biases
        avg_severity = sum(b.severity for b in analysis.biases) / total_biases

        return {
            "estimated_bias_reduction": round(fixable_ratio * avg_severity * 0.8, 4),
            "estimated_fairness_gain": round(fixable_ratio * 0.7, 4),
            "fixable_instances": len(applicable),
            "total_instances": total_biases,
        }
