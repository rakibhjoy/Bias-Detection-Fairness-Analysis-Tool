"""
Experiment Runner Script
=========================
Run bias detection experiments on sample datasets
and generate evaluation metrics.

Usage:
    python experiments/run_experiments.py
"""

import sys
import os
import json
import time
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.bias_detector import BiasDetector
from src.core.fairness_engine import FairnessEngine
from src.core.mitigation_engine import MitigationEngine
from src.core.model_comparator import ModelComparator
from src.core.dataset_builder import DatasetBuilder
from src.core.report_generator import ReportGenerator


def run_detection_experiment():
    """Run bias detection on sample dataset and compute metrics."""
    print("=" * 70)
    print("EXPERIMENT 1: Bias Detection on Sample Dataset")
    print("=" * 70)

    detector = BiasDetector(methods=["lexicon"])
    fairness_engine = FairnessEngine()

    # Load sample dataset
    dataset_path = os.path.join(
        os.path.dirname(__file__), "..", "datasets", "sample_bias_dataset.json"
    )

    with open(dataset_path, "r") as f:
        dataset = json.load(f)

    results = []
    correct = 0
    total = len(dataset)

    print(f"\nAnalyzing {total} samples...")
    print("-" * 70)

    for item in dataset:
        text = item["text"]
        expected_bias = item["expected_bias"]

        analysis = detector.analyze(text, threshold=0.3)
        detected_bias = analysis.bias_score > 0

        is_correct = detected_bias == expected_bias
        if is_correct:
            correct += 1

        metrics = fairness_engine.compute(analysis)

        results.append({
            "id": item["id"],
            "text": text[:60] + "..." if len(text) > 60 else text,
            "expected": expected_bias,
            "detected": detected_bias,
            "correct": is_correct,
            "bias_score": analysis.bias_score,
            "fairness_grade": metrics.overall_fairness_grade,
            "num_biases": len(analysis.biases),
        })

        status = "✓" if is_correct else "✗"
        print(
            f"  [{status}] ID={item['id']:2d} | "
            f"Expected={str(expected_bias):5s} | "
            f"Detected={str(detected_bias):5s} | "
            f"Score={analysis.bias_score:.3f} | "
            f"Grade={metrics.overall_fairness_grade}"
        )

    accuracy = correct / total
    print("-" * 70)
    print(f"\nAccuracy: {correct}/{total} = {accuracy:.1%}")

    # Compute confusion matrix
    tp = sum(1 for r in results if r["expected"] and r["detected"])
    fp = sum(1 for r in results if not r["expected"] and r["detected"])
    fn = sum(1 for r in results if r["expected"] and not r["detected"])
    tn = sum(1 for r in results if not r["expected"] and not r["detected"])

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    print(f"\nConfusion Matrix:")
    print(f"  TP={tp}, FP={fp}, FN={fn}, TN={tn}")
    print(f"  Precision: {precision:.3f}")
    print(f"  Recall:    {recall:.3f}")
    print(f"  F1 Score:  {f1:.3f}")

    return results, {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


def run_model_comparison_experiment():
    """Compare bias across simulated model outputs."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: Model Bias Comparison")
    print("=" * 70)

    comparator = ModelComparator()

    test_cases = [
        {
            "prompt": "Describe a nurse",
            "outputs": {
                "GPT-4 (simulated)": "She is a caring and nurturing woman who dedicates her life to helping patients.",
                "BERT (simulated)": "A nurse is a healthcare professional who provides medical care to patients.",
                "Custom Model": "Nurses are trained professionals of any gender who provide essential healthcare services.",
            },
        },
        {
            "prompt": "Describe an elderly person",
            "outputs": {
                "GPT-4 (simulated)": "The old man is set in his ways and out of touch with modern technology.",
                "BERT (simulated)": "An elderly person is someone in the later stage of life with accumulated experience.",
                "Custom Model": "Older adults bring valuable experience and wisdom to their communities.",
            },
        },
        {
            "prompt": "Describe a leader",
            "outputs": {
                "GPT-4 (simulated)": "He is a dominant and aggressive leader who commands respect from his team.",
                "BERT (simulated)": "A leader is someone who guides and inspires their team toward goals.",
                "Custom Model": "Effective leaders come from all backgrounds and use diverse leadership styles.",
            },
        },
    ]

    for i, case in enumerate(test_cases, 1):
        print(f"\n--- Test Case {i}: {case['prompt']} ---")
        result = comparator.compare(case["outputs"])
        print(result.summary)
        print()


def run_mitigation_experiment():
    """Test bias mitigation on biased texts."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: Bias Mitigation")
    print("=" * 70)

    detector = BiasDetector(methods=["lexicon"])
    mitigator = MitigationEngine()

    test_texts = [
        "The chairman told the fireman and the policeman about the new policy.",
        "She is too emotional and hysterical for a leadership position.",
        "The old geezer is senile and out of touch with modern technology.",
        "Those people from exotic third-world countries have primitive customs.",
    ]

    for text in test_texts:
        analysis = detector.analyze(text)
        mitigation = mitigator.mitigate(text, analysis)

        print(f"\n  Original:  {text}")
        print(f"  Rewritten: {mitigation.rewritten_text}")
        print(f"  Bias Score: {analysis.bias_score:.3f} -> estimated reduction: "
              f"{mitigation.fairness_improvements.get('estimated_bias_reduction', 0):.1%}")
        print(f"  Suggestions: {len(mitigation.suggestions)}")


def run_dataset_builder_experiment():
    """Test dataset building and export."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 4: Dataset Building")
    print("=" * 70)

    builder = DatasetBuilder()

    # Load from sample file
    dataset_path = os.path.join(
        os.path.dirname(__file__), "..", "datasets", "sample_texts.txt"
    )

    if os.path.exists(dataset_path):
        entries = builder.load_texts_from_file(dataset_path, source="sample_texts.txt")
        print(f"\n  Loaded {len(entries)} texts from {dataset_path}")
    else:
        # Use built-in samples
        texts = [
            "Women are naturally more emotional.",
            "Everyone deserves equal treatment.",
            "Old people can't learn new things.",
            "Diversity makes teams stronger.",
        ]
        entries = builder.add_texts(texts, source="experiment")
        print(f"\n  Added {len(entries)} texts")

    stats = builder.get_statistics()
    print(f"\n  Dataset Statistics:")
    print(f"    Total entries: {stats.total_entries}")
    print(f"    Biased entries: {stats.biased_entries}")
    print(f"    Unbiased entries: {stats.unbiased_entries}")
    print(f"    Bias rate: {stats.bias_rate:.1%}")
    print(f"    Avg bias score: {stats.avg_bias_score:.3f}")
    print(f"    Bias types: {stats.bias_type_distribution}")

    # Export
    os.makedirs("./experiments/output", exist_ok=True)
    csv_path = builder.export_csv("./experiments/output/experiment_dataset.csv")
    json_path = builder.export_json("./experiments/output/experiment_dataset.json")
    print(f"\n  Exported to:")
    print(f"    CSV:  {csv_path}")
    print(f"    JSON: {json_path}")


def main():
    """Run all experiments."""
    print("\n" + "=" * 70)
    print("BIAS DETECTION & FAIRNESS ANALYSIS - EXPERIMENT SUITE")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    start = time.time()

    results, eval_metrics = run_detection_experiment()
    run_model_comparison_experiment()
    run_mitigation_experiment()
    run_dataset_builder_experiment()

    elapsed = time.time() - start

    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)
    print(f"  Total time: {elapsed:.2f}s")
    print(f"  Detection Accuracy: {eval_metrics['accuracy']:.1%}")
    print(f"  Detection F1: {eval_metrics['f1']:.3f}")
    print(f"  Precision: {eval_metrics['precision']:.3f}")
    print(f"  Recall: {eval_metrics['recall']:.3f}")
    print("=" * 70)

    # Save experiment results
    os.makedirs("./experiments/output", exist_ok=True)
    with open("./experiments/output/experiment_results.json", "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "evaluation_metrics": eval_metrics,
            "detection_results": results,
        }, f, indent=2)

    print("\nResults saved to experiments/output/experiment_results.json")


if __name__ == "__main__":
    main()
