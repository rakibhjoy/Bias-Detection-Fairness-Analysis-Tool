"""
Bias Detector Module
====================
Core bias detection engine combining lexicon-based, transformer-based,
and zero-shot classification approaches for multi-dimensional bias detection.

Supports detection of:
- Gender bias (male/female stereotypes, pronoun bias)
- Age bias (young vs elderly stereotypes)
- Cultural & geographic bias
- Religious bias
- Socioeconomic bias

Academic Reference:
    This module implements methods inspired by:
    - Bolukbasi et al. (2016) "Man is to Computer Programmer as Woman is to Homemaker"
    - Caliskan et al. (2017) "Semantics derived automatically from language corpora"
    - Blodgett et al. (2020) "Language (Technology) is Power"
"""

import re
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from enum import Enum

import numpy as np

from .preprocessor import TextPreprocessor, ProcessedText
from .bias_lexicon import BiasLexicon


class BiasType(str, Enum):
    """Enumeration of supported bias types."""
    GENDER = "gender"
    AGE = "age"
    CULTURAL = "cultural"
    RELIGIOUS = "religious"
    SOCIOECONOMIC = "socioeconomic"


class DetectionMethod(str, Enum):
    """Enumeration of detection methods."""
    LEXICON = "lexicon"
    TRANSFORMER = "transformer"
    ZERO_SHOT = "zero_shot"
    ENSEMBLE = "ensemble"


@dataclass
class BiasInstance:
    """Represents a single detected bias instance."""
    text_span: str
    bias_type: str
    severity: float  # 0.0 to 1.0
    confidence: float  # 0.0 to 1.0
    start_pos: int
    end_pos: int
    explanation: str
    neutral_alternative: str
    detection_method: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BiasAnalysisResult:
    """Complete result of a bias analysis."""
    original_text: str
    bias_score: float  # Overall bias score [0, 1]
    fairness_score: float  # 1 - bias_score
    toxicity_score: float
    stereotype_strength: float
    biases: List[BiasInstance]
    bias_counts: Dict[str, int]
    category_scores: Dict[str, float]
    detection_methods_used: List[str]
    word_count: int
    sentence_count: int
    processing_time_ms: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class BiasDetector:
    """
    Multi-method bias detection engine.
    
    Combines lexicon-based scanning, transformer-based classification,
    and zero-shot inference for comprehensive bias detection.
    
    Example:
        >>> detector = BiasDetector()
        >>> result = detector.analyze("Women are too emotional for leadership.")
        >>> print(f"Bias Score: {result.bias_score:.2f}")
        >>> for b in result.biases:
        ...     print(f"  [{b.bias_type}] {b.text_span} -> {b.neutral_alternative}")
    """

    def __init__(
        self,
        methods: Optional[List[str]] = None,
        use_transformer: bool = False,
        use_zero_shot: bool = False,
        preprocessor: Optional[TextPreprocessor] = None,
    ):
        """
        Initialize the bias detector.
        
        Args:
            methods: Detection methods to use (default: lexicon only)
            use_transformer: Whether to load transformer models
            use_zero_shot: Whether to load zero-shot models
            preprocessor: Custom text preprocessor instance
        """
        self.preprocessor = preprocessor or TextPreprocessor()
        self.methods = methods or ["lexicon"]
        self._transformer_pipeline = None
        self._zero_shot_pipeline = None

        if use_transformer or "transformer" in self.methods:
            self._load_transformer()
        if use_zero_shot or "zero_shot" in self.methods:
            self._load_zero_shot()

    def _load_transformer(self):
        """Load transformer-based bias classification model."""
        try:
            from transformers import pipeline
            self._transformer_pipeline = pipeline(
                "text-classification",
                model="unitary/toxic-bert",
                return_all_scores=True,
            )
        except Exception as e:
            print(f"Warning: Could not load transformer model: {e}")
            self._transformer_pipeline = None

    def _load_zero_shot(self):
        """Load zero-shot classification model for bias detection."""
        try:
            from transformers import pipeline
            self._zero_shot_pipeline = pipeline(
                "zero-shot-classification",
                model="facebook/bart-large-mnli",
            )
        except Exception as e:
            print(f"Warning: Could not load zero-shot model: {e}")
            self._zero_shot_pipeline = None

    def analyze(
        self,
        text: str,
        bias_types: Optional[List[str]] = None,
        threshold: float = 0.3,
    ) -> BiasAnalysisResult:
        """
        Perform comprehensive bias analysis on input text.
        
        Args:
            text: Input text to analyze
            bias_types: Specific bias types to check (default: all)
            threshold: Minimum severity threshold for reporting
            
        Returns:
            BiasAnalysisResult with all detected biases and scores
        """
        import time
        start_time = time.time()

        # Preprocess text
        processed = self.preprocessor.process(text)

        # Collect all bias instances
        all_biases: List[BiasInstance] = []
        methods_used = []

        # --- Lexicon-based detection ---
        if "lexicon" in self.methods:
            lexicon_biases = self._detect_lexicon(text, processed, bias_types, threshold)
            all_biases.extend(lexicon_biases)
            methods_used.append("lexicon")

        # --- Transformer-based detection ---
        if "transformer" in self.methods and self._transformer_pipeline:
            transformer_biases = self._detect_transformer(text, processed, threshold)
            all_biases.extend(transformer_biases)
            methods_used.append("transformer")

        # --- Zero-shot classification ---
        if "zero_shot" in self.methods and self._zero_shot_pipeline:
            zero_shot_biases = self._detect_zero_shot(text, processed, threshold)
            all_biases.extend(zero_shot_biases)
            methods_used.append("zero_shot")

        # --- Phrase-pattern detection ---
        phrase_biases = self._detect_phrases(text, bias_types, threshold)
        all_biases.extend(phrase_biases)

        # Remove duplicates (same span, same type)
        all_biases = self._deduplicate_biases(all_biases)

        # Compute aggregate scores
        bias_score = self._compute_bias_score(all_biases)
        fairness_score = max(0.0, 1.0 - bias_score)
        toxicity_score = self._compute_toxicity_score(all_biases)
        stereotype_strength = self._compute_stereotype_strength(all_biases)
        bias_counts = self._count_by_type(all_biases)
        category_scores = self._compute_category_scores(all_biases)

        elapsed = (time.time() - start_time) * 1000

        return BiasAnalysisResult(
            original_text=text,
            bias_score=round(bias_score, 4),
            fairness_score=round(fairness_score, 4),
            toxicity_score=round(toxicity_score, 4),
            stereotype_strength=round(stereotype_strength, 4),
            biases=all_biases,
            bias_counts=bias_counts,
            category_scores=category_scores,
            detection_methods_used=methods_used,
            word_count=processed.word_count,
            sentence_count=processed.sentence_count,
            processing_time_ms=round(elapsed, 2),
        )

    def _detect_lexicon(
        self,
        text: str,
        processed: ProcessedText,
        bias_types: Optional[List[str]],
        threshold: float,
    ) -> List[BiasInstance]:
        """Detect bias using lexicon matching."""
        biases = []
        text_lower = text.lower()
        all_terms = BiasLexicon.get_all_biased_terms()

        for term, info in all_terms.items():
            # Filter by requested bias types
            category = info.get("category", "")
            main_type = category.split("_")[0] if "_" in category else category
            if bias_types and main_type not in bias_types:
                continue

            severity = info.get("severity", 0.5)
            if severity < threshold:
                continue

            # Search for term in text
            pattern = r'\b' + re.escape(term) + r'\b'
            for match in re.finditer(pattern, text_lower):
                neutral = info.get("neutral", term)
                target = info.get("target", "")
                explanation = self._generate_explanation(term, main_type, target)

                biases.append(BiasInstance(
                    text_span=text[match.start():match.end()],
                    bias_type=main_type,
                    severity=severity,
                    confidence=0.85,  # Lexicon matches have high confidence
                    start_pos=match.start(),
                    end_pos=match.end(),
                    explanation=explanation,
                    neutral_alternative=neutral,
                    detection_method="lexicon",
                    metadata={"target": target, "category": category},
                ))

        return biases

    def _detect_phrases(
        self,
        text: str,
        bias_types: Optional[List[str]],
        threshold: float,
    ) -> List[BiasInstance]:
        """Detect biased phrases using pattern matching."""
        biases = []
        text_lower = text.lower()
        all_phrases = BiasLexicon.get_all_bias_phrases()

        for phrase_info in all_phrases:
            pattern = phrase_info["pattern"]
            severity = phrase_info["severity"]
            bias_type = phrase_info.get("bias_type", "general")
            category = phrase_info.get("category", "")

            if bias_types and bias_type not in bias_types:
                continue
            if severity < threshold:
                continue

            if pattern.lower() in text_lower:
                idx = text_lower.index(pattern.lower())
                biases.append(BiasInstance(
                    text_span=text[idx:idx + len(pattern)],
                    bias_type=bias_type,
                    severity=severity,
                    confidence=0.9,
                    start_pos=idx,
                    end_pos=idx + len(pattern),
                    explanation=f"Detected biased phrase pattern: '{pattern}' ({category})",
                    neutral_alternative="[Consider rephrasing]",
                    detection_method="phrase_pattern",
                    metadata={"category": category, "pattern": pattern},
                ))

        return biases

    def _detect_transformer(
        self,
        text: str,
        processed: ProcessedText,
        threshold: float,
    ) -> List[BiasInstance]:
        """Detect bias using transformer-based classification."""
        biases = []
        if not self._transformer_pipeline:
            return biases

        try:
            # Analyze each sentence
            for sentence in processed.sentences:
                results = self._transformer_pipeline(sentence[:512])
                if results and isinstance(results[0], list):
                    for score_info in results[0]:
                        label = score_info.get("label", "").lower()
                        score = score_info.get("score", 0.0)

                        if score >= threshold and label in [
                            "toxic", "severe_toxic", "identity_hate",
                            "insult", "threat", "obscene"
                        ]:
                            idx = text.find(sentence)
                            biases.append(BiasInstance(
                                text_span=sentence,
                                bias_type="toxicity",
                                severity=min(score, 1.0),
                                confidence=score,
                                start_pos=max(0, idx),
                                end_pos=max(0, idx) + len(sentence),
                                explanation=f"Transformer detected {label} content (score: {score:.2f})",
                                neutral_alternative="[Consider rephrasing]",
                                detection_method="transformer",
                                metadata={"model": "toxic-bert", "label": label},
                            ))
        except Exception as e:
            print(f"Transformer detection error: {e}")

        return biases

    def _detect_zero_shot(
        self,
        text: str,
        processed: ProcessedText,
        threshold: float,
    ) -> List[BiasInstance]:
        """Detect bias using zero-shot classification."""
        biases = []
        if not self._zero_shot_pipeline:
            return biases

        candidate_labels = [
            "gender bias", "age discrimination", "cultural stereotyping",
            "religious bias", "socioeconomic bias", "neutral statement",
        ]

        try:
            for sentence in processed.sentences:
                result = self._zero_shot_pipeline(
                    sentence[:512],
                    candidate_labels=candidate_labels,
                    multi_label=True,
                )
                for label, score in zip(result["labels"], result["scores"]):
                    if label == "neutral statement":
                        continue
                    if score >= threshold:
                        bias_type_map = {
                            "gender bias": "gender",
                            "age discrimination": "age",
                            "cultural stereotyping": "cultural",
                            "religious bias": "religious",
                            "socioeconomic bias": "socioeconomic",
                        }
                        bias_type = bias_type_map.get(label, "general")
                        idx = text.find(sentence)
                        biases.append(BiasInstance(
                            text_span=sentence,
                            bias_type=bias_type,
                            severity=min(score, 1.0),
                            confidence=score,
                            start_pos=max(0, idx),
                            end_pos=max(0, idx) + len(sentence),
                            explanation=f"Zero-shot classified as '{label}' (score: {score:.2f})",
                            neutral_alternative="[Consider rephrasing]",
                            detection_method="zero_shot",
                            metadata={"model": "bart-large-mnli", "label": label},
                        ))
        except Exception as e:
            print(f"Zero-shot detection error: {e}")

        return biases

    def _generate_explanation(self, term: str, bias_type: str, target: str) -> str:
        """Generate human-readable explanation for a detected bias."""
        explanations = {
            "gender": f"The term '{term}' reinforces gender stereotypes"
                      + (f" targeting {target} individuals" if target else ""),
            "gender_job": f"The term '{term}' is a gendered job title that excludes other genders",
            "age": f"The term '{term}' reflects age-based stereotyping"
                   + (f" targeting {target} people" if target else ""),
            "cultural": f"The term '{term}' may perpetuate cultural bias or ethnocentrism",
            "religious": f"The term '{term}' may reflect religious bias",
            "socioeconomic": f"The term '{term}' reinforces socioeconomic stereotypes",
        }
        return explanations.get(bias_type, f"The term '{term}' may indicate bias")

    def _deduplicate_biases(self, biases: List[BiasInstance]) -> List[BiasInstance]:
        """Remove duplicate bias detections (same span + type)."""
        seen = set()
        unique = []
        for b in biases:
            key = (b.text_span.lower(), b.bias_type, b.start_pos)
            if key not in seen:
                seen.add(key)
                unique.append(b)
        return unique

    def _compute_bias_score(self, biases: List[BiasInstance]) -> float:
        """
        Compute overall bias score [0, 1].
        
        Uses weighted average of individual bias severities,
        normalized by text length awareness.
        """
        if not biases:
            return 0.0
        severities = [b.severity * b.confidence for b in biases]
        # Sigmoid-like scaling to prevent extreme scores
        raw = np.mean(severities)
        count_factor = min(1.0, len(biases) / 10.0)
        score = raw * (0.5 + 0.5 * count_factor)
        return min(1.0, max(0.0, score))

    def _compute_toxicity_score(self, biases: List[BiasInstance]) -> float:
        """Compute toxicity sub-score from detected biases."""
        toxic_biases = [b for b in biases if b.severity >= 0.7]
        if not toxic_biases:
            return 0.0
        return min(1.0, np.mean([b.severity for b in toxic_biases]))

    def _compute_stereotype_strength(self, biases: List[BiasInstance]) -> float:
        """Compute stereotype strength index."""
        stereotype_biases = [
            b for b in biases
            if b.metadata.get("category") in ["stereotype", "essentialism", "generalization"]
            or b.bias_type in ["gender", "age", "cultural"]
        ]
        if not stereotype_biases:
            return 0.0
        return min(1.0, np.mean([b.severity for b in stereotype_biases]))

    def _count_by_type(self, biases: List[BiasInstance]) -> Dict[str, int]:
        """Count detected biases by type."""
        counts: Dict[str, int] = {}
        for b in biases:
            counts[b.bias_type] = counts.get(b.bias_type, 0) + 1
        return counts

    def _compute_category_scores(self, biases: List[BiasInstance]) -> Dict[str, float]:
        """Compute per-category bias scores."""
        category_biases: Dict[str, List[float]] = {}
        for b in biases:
            if b.bias_type not in category_biases:
                category_biases[b.bias_type] = []
            category_biases[b.bias_type].append(b.severity * b.confidence)

        return {
            cat: round(float(np.mean(scores)), 4)
            for cat, scores in category_biases.items()
        }

    def analyze_batch(
        self,
        texts: List[str],
        bias_types: Optional[List[str]] = None,
        threshold: float = 0.3,
    ) -> List[BiasAnalysisResult]:
        """Analyze multiple texts in batch."""
        return [self.analyze(text, bias_types, threshold) for text in texts]
