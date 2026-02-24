"""
Dataset Builder & Research Mode
================================
Tools for building, labeling, and exporting bias-annotated datasets
suitable for academic research publication.

Features:
- Automatic bias labeling
- Multi-format export (CSV, JSON, JSONL)
- Research-ready dataset statistics
- Data quality validation
- Stratified sampling
"""

import csv
import json
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional

from .bias_detector import BiasDetector, BiasAnalysisResult


@dataclass
class DatasetEntry:
    """A single entry in a bias-annotated dataset."""
    id: int
    text: str
    source: str
    bias_detected: bool
    bias_types: List[str]
    bias_score: float
    fairness_score: float
    num_biases: int
    severity_max: float
    severity_avg: float
    biased_terms: List[str]
    neutral_alternatives: List[str]
    annotations: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""


@dataclass
class DatasetStatistics:
    """Statistics for a bias-annotated dataset."""
    total_entries: int
    biased_entries: int
    unbiased_entries: int
    bias_rate: float
    avg_bias_score: float
    bias_type_distribution: Dict[str, int]
    severity_distribution: Dict[str, int]
    avg_text_length: float
    sources: List[str]
    created_at: str


class DatasetBuilder:
    """
    Build research-grade bias-annotated datasets.
    
    Example:
        >>> builder = DatasetBuilder()
        >>> builder.add_texts([
        ...     "Women are too emotional for leadership.",
        ...     "Everyone deserves equal opportunities.",
        ... ], source="manual")
        >>> stats = builder.get_statistics()
        >>> builder.export_csv("bias_dataset.csv")
    """

    def __init__(self, detector: Optional[BiasDetector] = None):
        self.detector = detector or BiasDetector()
        self.entries: List[DatasetEntry] = []
        self._next_id = 1

    def add_text(
        self,
        text: str,
        source: str = "manual",
        annotations: Optional[Dict[str, Any]] = None,
    ) -> DatasetEntry:
        """
        Add a text to the dataset with automatic bias annotation.
        
        Args:
            text: Text to analyze and add
            source: Source of the text (e.g., "manual", "gpt-4", "web")
            annotations: Additional manual annotations
            
        Returns:
            Created DatasetEntry
        """
        analysis = self.detector.analyze(text)
        return self._create_entry(text, source, analysis, annotations)

    def add_texts(
        self,
        texts: List[str],
        source: str = "manual",
    ) -> List[DatasetEntry]:
        """Add multiple texts to the dataset."""
        return [self.add_text(text, source) for text in texts]

    def add_from_analysis(
        self,
        text: str,
        analysis: BiasAnalysisResult,
        source: str = "pre-analyzed",
    ) -> DatasetEntry:
        """Add an entry from a pre-computed analysis."""
        return self._create_entry(text, source, analysis)

    def _create_entry(
        self,
        text: str,
        source: str,
        analysis: BiasAnalysisResult,
        annotations: Optional[Dict[str, Any]] = None,
    ) -> DatasetEntry:
        """Create a dataset entry from analysis results."""
        biased_terms = [b.text_span for b in analysis.biases]
        neutral_alts = [b.neutral_alternative for b in analysis.biases]
        bias_types = list(set(b.bias_type for b in analysis.biases))

        severities = [b.severity for b in analysis.biases]
        max_sev = max(severities) if severities else 0.0
        avg_sev = sum(severities) / len(severities) if severities else 0.0

        entry = DatasetEntry(
            id=self._next_id,
            text=text,
            source=source,
            bias_detected=len(analysis.biases) > 0,
            bias_types=bias_types,
            bias_score=analysis.bias_score,
            fairness_score=analysis.fairness_score,
            num_biases=len(analysis.biases),
            severity_max=round(max_sev, 4),
            severity_avg=round(avg_sev, 4),
            biased_terms=biased_terms,
            neutral_alternatives=neutral_alts,
            annotations=annotations or {},
            timestamp=datetime.now().isoformat(),
        )

        self.entries.append(entry)
        self._next_id += 1
        return entry

    def get_statistics(self) -> DatasetStatistics:
        """Compute dataset statistics."""
        if not self.entries:
            return DatasetStatistics(
                total_entries=0, biased_entries=0, unbiased_entries=0,
                bias_rate=0.0, avg_bias_score=0.0,
                bias_type_distribution={}, severity_distribution={},
                avg_text_length=0.0, sources=[],
                created_at=datetime.now().isoformat(),
            )

        biased = [e for e in self.entries if e.bias_detected]
        bias_type_dist: Dict[str, int] = {}
        for e in self.entries:
            for bt in e.bias_types:
                bias_type_dist[bt] = bias_type_dist.get(bt, 0) + 1

        severity_dist = {"low": 0, "medium": 0, "high": 0, "critical": 0}
        for e in self.entries:
            if e.severity_max < 0.3:
                severity_dist["low"] += 1
            elif e.severity_max < 0.6:
                severity_dist["medium"] += 1
            elif e.severity_max < 0.8:
                severity_dist["high"] += 1
            else:
                severity_dist["critical"] += 1

        return DatasetStatistics(
            total_entries=len(self.entries),
            biased_entries=len(biased),
            unbiased_entries=len(self.entries) - len(biased),
            bias_rate=round(len(biased) / len(self.entries), 4),
            avg_bias_score=round(
                sum(e.bias_score for e in self.entries) / len(self.entries), 4
            ),
            bias_type_distribution=bias_type_dist,
            severity_distribution=severity_dist,
            avg_text_length=round(
                sum(len(e.text) for e in self.entries) / len(self.entries), 1
            ),
            sources=list(set(e.source for e in self.entries)),
            created_at=datetime.now().isoformat(),
        )

    def export_csv(self, filepath: str) -> str:
        """Export dataset to CSV format."""
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else ".", exist_ok=True)

        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "id", "text", "source", "bias_detected",
                "bias_types", "bias_score", "fairness_score",
                "num_biases", "severity_max", "severity_avg",
                "biased_terms", "neutral_alternatives", "timestamp",
            ])
            for e in self.entries:
                writer.writerow([
                    e.id, e.text, e.source, e.bias_detected,
                    "|".join(e.bias_types), e.bias_score, e.fairness_score,
                    e.num_biases, e.severity_max, e.severity_avg,
                    "|".join(e.biased_terms), "|".join(e.neutral_alternatives),
                    e.timestamp,
                ])

        return filepath

    def export_json(self, filepath: str) -> str:
        """Export dataset to JSON format."""
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else ".", exist_ok=True)

        data = {
            "metadata": {
                "tool": "Bias Detection & Fairness Analysis Tool",
                "version": "1.0.0",
                "created_at": datetime.now().isoformat(),
                "total_entries": len(self.entries),
            },
            "statistics": asdict(self.get_statistics()),
            "entries": [asdict(e) for e in self.entries],
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        return filepath

    def export_jsonl(self, filepath: str) -> str:
        """Export dataset to JSONL format (one JSON per line)."""
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else ".", exist_ok=True)

        with open(filepath, "w", encoding="utf-8") as f:
            for e in self.entries:
                f.write(json.dumps(asdict(e), ensure_ascii=False) + "\n")

        return filepath

    def load_texts_from_file(
        self,
        filepath: str,
        source: Optional[str] = None,
    ) -> List[DatasetEntry]:
        """
        Load texts from a file and add to dataset.
        
        Supports: .txt (one text per line), .csv, .json
        """
        src = source or os.path.basename(filepath)
        ext = Path(filepath).suffix.lower()

        if ext == ".txt":
            with open(filepath, "r", encoding="utf-8") as f:
                texts = [line.strip() for line in f if line.strip()]
            return self.add_texts(texts, src)

        elif ext == ".csv":
            texts = []
            with open(filepath, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    text = row.get("text", row.get("content", ""))
                    if text:
                        texts.append(text)
            return self.add_texts(texts, src)

        elif ext == ".json":
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                texts = [
                    item.get("text", item.get("content", str(item)))
                    if isinstance(item, dict) else str(item)
                    for item in data
                ]
            elif isinstance(data, dict) and "texts" in data:
                texts = data["texts"]
            else:
                texts = [str(data)]
            return self.add_texts(texts, src)

        else:
            raise ValueError(f"Unsupported file format: {ext}")

    def clear(self):
        """Clear all entries."""
        self.entries.clear()
        self._next_id = 1
