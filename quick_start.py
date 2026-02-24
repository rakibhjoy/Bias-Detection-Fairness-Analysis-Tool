"""
Quick Start Demo Script
========================
Run this to verify the tool works and see all features in action.

Usage:
    python quick_start.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))


def main():
    print("=" * 70)
    print("  BIAS DETECTION & FAIRNESS ANALYSIS TOOL — Quick Start Demo")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. Bias Detection
    # ------------------------------------------------------------------
    print("\n[1/5] BIAS DETECTION")
    print("-" * 50)

    from src.core.bias_detector import BiasDetector

    detector = BiasDetector()

    examples = [
        "Women are naturally more emotional while men are better leaders.",
        "Old people can't learn new technology. They are out of touch.",
        "Those people from developing countries are uncivilized and backward.",
        "Everyone deserves equal opportunities regardless of background.",
    ]

    for text in examples:
        result = detector.analyze(text, threshold=0.3)
        status = "⚠️  BIASED" if result.bias_score > 0 else "✅ NEUTRAL"
        print(f"\n  {status}  (score={result.bias_score:.3f})")
        print(f"  Text: \"{text[:70]}{'...' if len(text) > 70 else ''}\"")
        for b in result.biases[:3]:
            print(f"    → [{b.bias_type}] \"{b.text_span}\" → \"{b.neutral_alternative}\"")

    # ------------------------------------------------------------------
    # 2. Fairness Metrics
    # ------------------------------------------------------------------
    print("\n\n[2/5] FAIRNESS METRICS")
    print("-" * 50)

    from src.core.fairness_engine import FairnessEngine

    engine = FairnessEngine()
    result = detector.analyze(examples[0])
    metrics = engine.compute(result)

    print(f"  Fairness Grade:         {metrics.overall_fairness_grade}")
    print(f"  Demographic Parity:     {metrics.demographic_parity:.4f}")
    print(f"  Equalized Odds:         {metrics.equalized_odds:.4f}")
    print(f"  Disparate Impact:       {metrics.disparate_impact:.4f}")
    print(f"  Bias Intensity:         {metrics.bias_intensity_score:.4f}")
    print(f"  Individual Fairness:    {metrics.individual_fairness:.4f}")
    print(f"  Group Fairness:         {metrics.group_fairness:.4f}")

    # ------------------------------------------------------------------
    # 3. Bias Mitigation
    # ------------------------------------------------------------------
    print("\n\n[3/5] BIAS MITIGATION")
    print("-" * 50)

    from src.core.mitigation_engine import MitigationEngine

    mitigator = MitigationEngine()
    text = "The chairman told the stewardess to ask the fireman for help."
    analysis = detector.analyze(text)
    mitigation = mitigator.mitigate(text, analysis)

    print(f"  Original:  {mitigation.original_text}")
    print(f"  Rewritten: {mitigation.rewritten_text}")
    print(f"  Suggestions: {len(mitigation.suggestions)}")
    print(f"  Techniques:  {len(mitigation.debiasing_techniques)}")

    # ------------------------------------------------------------------
    # 4. Model Comparison
    # ------------------------------------------------------------------
    print("\n\n[4/5] MODEL COMPARISON")
    print("-" * 50)

    from src.core.model_comparator import ModelComparator

    comparator = ModelComparator(detector=detector, fairness_engine=engine)
    comparison = comparator.compare({
        "GPT-4": "Women are naturally more nurturing and emotional, making them ideal caregivers.",
        "BERT": "Caregiving roles can be performed effectively by individuals of any gender.",
        "Custom": "Studies show nurturing ability is not determined by gender but personality.",
    })

    print(f"  Best Model:  {comparison.best_model}")
    print(f"  Worst Model: {comparison.worst_model}")
    for entry in comparison.leaderboard:
        print(f"    #{entry['rank']} {entry['model']:15s} "
              f"Grade={entry['fairness_grade']}  "
              f"Bias={entry['bias_score']:.3f}  "
              f"Fairness={entry['fairness_score']:.3f}")

    # ------------------------------------------------------------------
    # 5. Dataset Builder
    # ------------------------------------------------------------------
    print("\n\n[5/5] DATASET BUILDER")
    print("-" * 50)

    from src.core.dataset_builder import DatasetBuilder

    builder = DatasetBuilder(detector=detector)
    builder.add_texts([
        "Women are too emotional for leadership.",
        "Equal pay for equal work.",
        "Senior citizens can't understand modern tech.",
    ], source="demo")

    stats = builder.get_statistics()
    print(f"  Total Entries: {stats.total_entries}")
    print(f"  Biased:        {stats.biased_entries}")
    print(f"  Unbiased:      {stats.unbiased_entries}")
    print(f"  Bias Rate:     {stats.bias_rate:.1%}")

    # ------------------------------------------------------------------
    # Done
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("  ✅ ALL FEATURES WORKING!")
    print("=" * 70)
    print("""
  NEXT STEPS:
  ─────────────────────────────────────────────────
  1. Start the API:       uvicorn src.api.main:app --reload --port 8000
  2. Open API docs:       http://localhost:8000/docs
  3. Start dashboard:     streamlit run src/dashboard/app.py
  4. Open dashboard:      http://localhost:8501
  5. Run experiments:     python experiments/run_experiments.py
  6. Run tests:           pytest tests/ -v
  7. Read full guide:     docs/USAGE_GUIDE.md
    """)


if __name__ == "__main__":
    main()
