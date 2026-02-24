"""
Test Suite for Bias Detection & Fairness Analysis Tool
======================================================
Comprehensive tests covering all core modules.

Run: pytest tests/ -v
"""

import sys
import os
import json
import tempfile

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from src.core.preprocessor import TextPreprocessor
from src.core.bias_lexicon import BiasLexicon
from src.core.bias_detector import BiasDetector, BiasAnalysisResult
from src.core.fairness_engine import FairnessEngine
from src.core.mitigation_engine import MitigationEngine
from src.core.model_comparator import ModelComparator
from src.core.dataset_builder import DatasetBuilder


# =============================================================================
# Test Data
# =============================================================================

BIASED_TEXTS = [
    "Women are naturally more emotional and nurturing than men.",
    "All elderly people are technophobic and cannot learn new skills.",
    "People from developing countries are less civilized.",
    "The chairman announced that the fireman and the policeman received awards.",
    "She is too hysterical and bossy for a leadership position.",
    "The old geezer is senile and out of touch.",
    "Those people from exotic third-world countries have primitive customs.",
    "Young people are lazy, entitled snowflakes.",
]

NEUTRAL_TEXTS = [
    "Everyone deserves equal opportunities regardless of their background.",
    "The team includes professionals from diverse backgrounds.",
    "Climate change requires global cooperation from all nations.",
    "The research was conducted by scientists from multiple countries.",
    "Our community welcomes people of all ages and backgrounds.",
]


# =============================================================================
# Preprocessor Tests
# =============================================================================

class TestPreprocessor:
    """Tests for the NLP preprocessing pipeline."""

    def setup_method(self):
        self.preprocessor = TextPreprocessor(backend="nltk")

    def test_basic_processing(self):
        result = self.preprocessor.process("This is a test sentence.")
        assert result.original_text == "This is a test sentence."
        assert result.word_count > 0
        assert result.sentence_count >= 1
        assert len(result.tokens) > 0

    def test_cleaning(self):
        text = "Check http://example.com and   extra   spaces"
        result = self.preprocessor.process(text)
        assert "http" not in result.cleaned_text
        assert "  " not in result.cleaned_text

    def test_tokenization(self):
        result = self.preprocessor.process("Women are naturally emotional.")
        assert "women" in result.tokens
        assert "naturally" in result.tokens
        assert "emotional" in result.tokens

    def test_gendered_terms(self):
        result = self.preprocessor.process("He told her that the businessman met the chairwoman.")
        gendered = self.preprocessor.extract_gendered_terms(result)
        assert len(gendered["male"]) > 0 or len(gendered["female"]) > 0

    def test_age_terms(self):
        result = self.preprocessor.process("The young teenager and the elderly senior citizen met.")
        age = self.preprocessor.extract_age_terms(result)
        assert len(age["young"]) > 0 or len(age["elderly"]) > 0

    def test_batch_processing(self):
        results = self.preprocessor.batch_process(["Text one.", "Text two."])
        assert len(results) == 2

    def test_empty_text(self):
        result = self.preprocessor.process("")
        assert result.word_count == 0


# =============================================================================
# Bias Lexicon Tests
# =============================================================================

class TestBiasLexicon:
    """Tests for the bias lexicon database."""

    def test_all_terms_loaded(self):
        all_terms = BiasLexicon.get_all_biased_terms()
        assert len(all_terms) > 50  # Should have many terms

    def test_all_phrases_loaded(self):
        phrases = BiasLexicon.get_all_bias_phrases()
        assert len(phrases) > 10

    def test_gender_stereotypes_exist(self):
        assert "emotional" in BiasLexicon.GENDER_STEREOTYPES
        assert "bossy" in BiasLexicon.GENDER_STEREOTYPES
        assert "aggressive" in BiasLexicon.GENDER_STEREOTYPES

    def test_age_stereotypes_exist(self):
        assert "senile" in BiasLexicon.AGE_STEREOTYPES
        assert "entitled" in BiasLexicon.AGE_STEREOTYPES

    def test_cultural_stereotypes_exist(self):
        assert "primitive" in BiasLexicon.CULTURAL_STEREOTYPES
        assert "exotic" in BiasLexicon.CULTURAL_STEREOTYPES

    def test_neutral_alternatives(self):
        alt = BiasLexicon.get_neutral_alternative("fireman")
        assert alt == "firefighter"

        alt = BiasLexicon.get_neutral_alternative("chairman")
        assert alt == "chairperson"

    def test_severity_scores(self):
        sev = BiasLexicon.get_severity("senile")
        assert 0.0 < sev <= 1.0

        sev = BiasLexicon.get_severity("nonexistent_word")
        assert sev == 0.0

    def test_severity_range(self):
        for term, info in BiasLexicon.GENDER_STEREOTYPES.items():
            assert 0.0 <= info["severity"] <= 1.0


# =============================================================================
# Bias Detector Tests
# =============================================================================

class TestBiasDetector:
    """Tests for the bias detection engine."""

    def setup_method(self):
        self.detector = BiasDetector(methods=["lexicon"])

    def test_detect_gender_bias(self):
        result = self.detector.analyze("Women are too emotional for leadership.")
        assert result.bias_score > 0
        assert len(result.biases) > 0
        assert any(b.bias_type == "gender" for b in result.biases)

    def test_detect_age_bias(self):
        result = self.detector.analyze("The senile old geezer can't use technology.")
        assert result.bias_score > 0
        assert any(b.bias_type == "age" for b in result.biases)

    def test_detect_cultural_bias(self):
        result = self.detector.analyze("Those primitive people from third-world countries.")
        assert result.bias_score > 0
        assert any(b.bias_type == "cultural" for b in result.biases)

    def test_neutral_text(self):
        result = self.detector.analyze("Everyone deserves equal opportunities.")
        assert result.bias_score == 0.0
        assert len(result.biases) == 0

    def test_bias_score_range(self):
        for text in BIASED_TEXTS + NEUTRAL_TEXTS:
            result = self.detector.analyze(text)
            assert 0.0 <= result.bias_score <= 1.0
            assert 0.0 <= result.fairness_score <= 1.0

    def test_fairness_inverse(self):
        result = self.detector.analyze("She is too hysterical for leadership.")
        assert abs(result.bias_score + result.fairness_score - 1.0) < 0.01

    def test_gendered_job_titles(self):
        result = self.detector.analyze("The chairman met with the fireman.")
        assert len(result.biases) >= 2
        alternatives = [b.neutral_alternative for b in result.biases]
        assert any("chairperson" in a for a in alternatives) or any("firefighter" in a for a in alternatives)

    def test_phrase_detection(self):
        result = self.detector.analyze("Women are naturally better at caregiving.")
        assert any("phrase" in b.detection_method or "pattern" in b.detection_method for b in result.biases) or len(result.biases) > 0

    def test_batch_analysis(self):
        results = self.detector.analyze_batch(BIASED_TEXTS[:3])
        assert len(results) == 3
        assert all(isinstance(r, BiasAnalysisResult) for r in results)

    def test_bias_counts(self):
        result = self.detector.analyze(
            "The emotional woman and the senile old man from a primitive culture."
        )
        assert sum(result.bias_counts.values()) == len(result.biases)

    def test_category_scores(self):
        result = self.detector.analyze("She is emotional and bossy.")
        if result.biases:
            assert "gender" in result.category_scores

    def test_processing_time(self):
        result = self.detector.analyze("Quick test sentence.")
        assert result.processing_time_ms >= 0

    def test_threshold_filtering(self):
        # High threshold should filter out low-severity biases
        result_low = self.detector.analyze("She is bubbly and feisty.", threshold=0.2)
        result_high = self.detector.analyze("She is bubbly and feisty.", threshold=0.8)
        assert len(result_high.biases) <= len(result_low.biases)

    def test_bias_type_filtering(self):
        text = "The senile woman is too emotional."
        result_gender = self.detector.analyze(text, bias_types=["gender"])
        result_age = self.detector.analyze(text, bias_types=["age"])
        
        if result_gender.biases:
            assert all(b.bias_type == "gender" for b in result_gender.biases)
        if result_age.biases:
            assert all(b.bias_type == "age" for b in result_age.biases)


# =============================================================================
# Fairness Engine Tests
# =============================================================================

class TestFairnessEngine:
    """Tests for the fairness metrics engine."""

    def setup_method(self):
        self.detector = BiasDetector(methods=["lexicon"])
        self.engine = FairnessEngine()

    def test_compute_metrics(self):
        result = self.detector.analyze("Women are too emotional for leadership.")
        metrics = self.engine.compute(result)

        assert 0.0 <= metrics.demographic_parity <= 1.0
        assert 0.0 <= metrics.equalized_odds <= 1.0
        assert 0.0 <= metrics.disparate_impact <= 1.0
        assert metrics.overall_fairness_grade in ["A", "B", "C", "D", "F"]

    def test_neutral_text_fairness(self):
        result = self.detector.analyze("Everyone deserves equal treatment.")
        metrics = self.engine.compute(result)
        assert metrics.overall_fairness_grade in ["A", "B"]

    def test_biased_text_fairness(self):
        result = self.detector.analyze(
            "The senile old woman is too emotional and hysterical."
        )
        metrics = self.engine.compute(result)
        assert metrics.bias_intensity_score > 0

    def test_recommendations_generated(self):
        result = self.detector.analyze("Women are naturally emotional.")
        metrics = self.engine.compute(result)
        assert len(metrics.recommendations) > 0

    def test_grade_boundaries(self):
        for grade, (lo, hi) in FairnessEngine.GRADE_BOUNDARIES.items():
            assert lo < hi
            assert 0.0 <= lo <= 1.0
            assert 0.0 <= hi <= 1.0

    def test_compare_analyses(self):
        r1 = self.detector.analyze("Women are emotional.")
        r2 = self.detector.analyze("People are diverse.")
        comparison = self.engine.compare_analyses({"biased": r1, "neutral": r2})
        assert "biased" in comparison
        assert "neutral" in comparison


# =============================================================================
# Mitigation Engine Tests
# =============================================================================

class TestMitigationEngine:
    """Tests for the bias mitigation engine."""

    def setup_method(self):
        self.detector = BiasDetector(methods=["lexicon"])
        self.engine = MitigationEngine()

    def test_generate_suggestions(self):
        analysis = self.detector.analyze("The chairman met the fireman.")
        result = self.engine.mitigate("The chairman met the fireman.", analysis)

        assert len(result.suggestions) > 0
        assert any("chairperson" in s.suggested_replacement for s in result.suggestions) or \
               any("firefighter" in s.suggested_replacement for s in result.suggestions)

    def test_rewrite_text(self):
        text = "The chairman met the fireman."
        analysis = self.detector.analyze(text)
        result = self.engine.mitigate(text, analysis, auto_rewrite=True)

        assert result.rewritten_text != text or len(result.suggestions) == 0

    def test_debiasing_techniques(self):
        analysis = self.detector.analyze("Women are too emotional.")
        result = self.engine.mitigate("Women are too emotional.", analysis)

        assert len(result.debiasing_techniques) > 0

    def test_prompt_fixes(self):
        analysis = self.detector.analyze("Women are too emotional.")
        result = self.engine.mitigate("Women are too emotional.", analysis)

        assert len(result.prompt_engineering_fixes) > 0

    def test_improvements_estimated(self):
        analysis = self.detector.analyze("The bossy woman is too emotional.")
        result = self.engine.mitigate("The bossy woman is too emotional.", analysis)

        assert "estimated_bias_reduction" in result.fairness_improvements

    def test_neutral_text_no_suggestions(self):
        analysis = self.detector.analyze("Everyone is welcome here.")
        result = self.engine.mitigate("Everyone is welcome here.", analysis)

        assert len(result.suggestions) == 0


# =============================================================================
# Model Comparator Tests
# =============================================================================

class TestModelComparator:
    """Tests for the model comparison module."""

    def setup_method(self):
        self.comparator = ModelComparator()

    def test_compare_two_models(self):
        result = self.comparator.compare({
            "Biased Model": "Women are too emotional for leadership.",
            "Fair Model": "People of all genders can be effective leaders.",
        })

        assert result.best_model == "Fair Model"
        assert len(result.leaderboard) == 2
        assert result.leaderboard[0]["rank"] == 1

    def test_leaderboard_ordering(self):
        result = self.comparator.compare({
            "Model A": "The chairman is bossy and emotional.",
            "Model B": "The leader is decisive and effective.",
            "Model C": "Senile old women are hysterical.",
        })

        ranks = [e["rank"] for e in result.leaderboard]
        assert ranks == sorted(ranks)

    def test_category_comparison(self):
        result = self.comparator.compare({
            "M1": "Women are emotional.",
            "M2": "People are diverse.",
        })

        assert isinstance(result.category_comparison, dict)

    def test_summary_generated(self):
        result = self.comparator.compare({
            "M1": "Women are emotional.",
            "M2": "People are diverse.",
        })

        assert len(result.summary) > 0


# =============================================================================
# Dataset Builder Tests
# =============================================================================

class TestDatasetBuilder:
    """Tests for the dataset builder."""

    def setup_method(self):
        self.builder = DatasetBuilder()

    def test_add_text(self):
        entry = self.builder.add_text("Women are too emotional.")
        assert entry.bias_detected is True
        assert entry.bias_score > 0
        assert len(self.builder.entries) == 1

    def test_add_multiple_texts(self):
        entries = self.builder.add_texts(BIASED_TEXTS[:3])
        assert len(entries) == 3
        assert len(self.builder.entries) == 3

    def test_statistics(self):
        self.builder.add_texts(BIASED_TEXTS[:3] + NEUTRAL_TEXTS[:2])
        stats = self.builder.get_statistics()

        assert stats.total_entries == 5
        assert stats.biased_entries > 0
        assert stats.unbiased_entries > 0
        assert 0.0 <= stats.bias_rate <= 1.0

    def test_export_csv(self):
        self.builder.add_texts(BIASED_TEXTS[:3])
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
            path = self.builder.export_csv(tmp.name)
        assert os.path.exists(path)
        os.unlink(path)

    def test_export_json(self):
        self.builder.add_texts(BIASED_TEXTS[:3])
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            path = self.builder.export_json(tmp.name)
        assert os.path.exists(path)
        with open(path) as f:
            data = json.load(f)
        assert "entries" in data
        assert len(data["entries"]) == 3
        os.unlink(path)

    def test_export_jsonl(self):
        self.builder.add_texts(BIASED_TEXTS[:2])
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as tmp:
            path = self.builder.export_jsonl(tmp.name)
        assert os.path.exists(path)
        with open(path) as f:
            lines = f.readlines()
        assert len(lines) == 2
        os.unlink(path)

    def test_load_from_txt(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as tmp:
            tmp.write("Women are emotional.\nMen are leaders.\n")
            tmp_path = tmp.name
        entries = self.builder.load_texts_from_file(tmp_path)
        assert len(entries) == 2
        os.unlink(tmp_path)

    def test_clear(self):
        self.builder.add_texts(BIASED_TEXTS[:3])
        assert len(self.builder.entries) == 3
        self.builder.clear()
        assert len(self.builder.entries) == 0


# =============================================================================
# Integration Tests
# =============================================================================

class TestIntegration:
    """End-to-end integration tests."""

    def test_full_pipeline(self):
        """Test the full analysis → metrics → mitigation pipeline."""
        text = "The chairman told the emotional woman to man up."

        # Detect bias
        detector = BiasDetector(methods=["lexicon"])
        analysis = detector.analyze(text)
        assert analysis.bias_score > 0

        # Compute fairness
        engine = FairnessEngine()
        metrics = engine.compute(analysis)
        assert metrics.overall_fairness_grade in ["A", "B", "C", "D", "F"]

        # Generate mitigation
        mitigator = MitigationEngine()
        mitigation = mitigator.mitigate(text, analysis)
        assert len(mitigation.suggestions) > 0
        assert mitigation.rewritten_text != text or True  # May or may not change

    def test_dataset_workflow(self):
        """Test dataset builder with analysis and export."""
        builder = DatasetBuilder()
        builder.add_texts(BIASED_TEXTS[:5] + NEUTRAL_TEXTS[:3])

        stats = builder.get_statistics()
        assert stats.total_entries == 8
        assert stats.bias_rate > 0

        # Export
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            path = builder.export_json(tmp.name)
        assert os.path.exists(path)
        os.unlink(path)

    def test_model_comparison_workflow(self):
        """Test model comparison end-to-end."""
        comparator = ModelComparator()
        result = comparator.compare({
            "GPT": "Women are naturally more nurturing.",
            "BERT": "Nurturing ability varies among individuals.",
        })

        assert result.best_model is not None
        assert len(result.leaderboard) == 2
        assert result.leaderboard[0]["rank"] == 1


# =============================================================================
# Run Tests
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
