# 📘 Complete Usage Guide — Bias Detection & Fairness Analysis Tool

> A step-by-step guide covering installation, running, Python API usage,
> REST API usage, dashboard, experiments, and deployment.

---

## Table of Contents

1. [Installation & Setup](#1-installation--setup)
2. [Running the Tool](#2-running-the-tool)
3. [Using the Python API (Code)](#3-using-the-python-api-code)
4. [Using the REST API (HTTP)](#4-using-the-rest-api-http)
5. [Using the Streamlit Dashboard (UI)](#5-using-the-streamlit-dashboard-ui)
6. [Running Experiments](#6-running-experiments)
7. [Building Research Datasets](#7-building-research-datasets)
8. [Generating Reports](#8-generating-reports)
9. [Model Comparison](#9-model-comparison)
10. [Docker Deployment](#10-docker-deployment)
11. [Project Structure Reference](#11-project-structure-reference)
12. [Troubleshooting](#12-troubleshooting)

---

## 1. Installation & Setup

### Prerequisites

- Python 3.9 or higher
- pip (Python package manager)
- Git (optional)

### Step-by-step Installation

```bash
# 1. Open a terminal and navigate to the project folder
cd "c:\Users\monirul\Desktop\bin\bais detection tools\bias_detection_tool"

# 2. Create a virtual environment
python -m venv venv

# 3. Activate the virtual environment
# On Windows (Git Bash / bash):
source venv/Scripts/activate
# On Windows (CMD):
venv\Scripts\activate
# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On Mac/Linux:
source venv/bin/activate

# 4. Install core dependencies
pip install fastapi uvicorn pydantic pydantic-settings python-multipart
pip install spacy nltk scikit-learn numpy pandas scipy
pip install streamlit plotly matplotlib seaborn wordcloud
pip install sqlalchemy aiosqlite
pip install "python-jose[cryptography]" "passlib[bcrypt]" bcrypt
pip install fpdf2 jinja2 httpx aiofiles loguru tqdm
pip install pytest pytest-asyncio pytest-cov

# 5. Download NLP model
python -m spacy download en_core_web_sm

# 6. (Optional) For transformer-based detection:
pip install torch transformers fairlearn

# 7. Set up environment variables
cp .env.example .env

# 8. Initialize the database
python -m src.database.init_db
```

You should see: `Database initialized successfully.`

---

## 2. Running the Tool

There are **3 ways** to use the tool:

| Method | Best For | Command |
|--------|----------|---------|
| **Python API** | Scripting, research, integration | `python your_script.py` |
| **REST API** | Web apps, chatbot integration | `uvicorn src.api.main:app --reload` |
| **Dashboard** | Visual analysis, demos | `streamlit run src/dashboard/app.py` |

### Quick Verification

```bash
# Verify everything works (run from project root):
python -c "
from src.core.bias_detector import BiasDetector
d = BiasDetector()
r = d.analyze('Women are too emotional for leadership.')
print(f'Bias Score: {r.bias_score}')
print(f'Biases Found: {len(r.biases)}')
for b in r.biases:
    print(f'  [{b.bias_type}] \"{b.text_span}\" -> \"{b.neutral_alternative}\"')
"
```

---

## 3. Using the Python API (Code)

### 3.1 Basic Bias Detection

```python
from src.core.bias_detector import BiasDetector

# Create detector (lexicon-based, no GPU required)
detector = BiasDetector()

# Analyze a single text
text = "Women are naturally better at nurturing while men excel at leadership."
result = detector.analyze(text)

# View results
print(f"Bias Score:          {result.bias_score}")       # 0.0 (no bias) to 1.0 (severe)
print(f"Fairness Score:      {result.fairness_score}")    # 1.0 - bias_score
print(f"Toxicity Score:      {result.toxicity_score}")
print(f"Stereotype Strength: {result.stereotype_strength}")
print(f"Biases Found:        {len(result.biases)}")
print(f"Processing Time:     {result.processing_time_ms:.1f} ms")

# Show each detected bias
for b in result.biases:
    print(f"\n  Term:        \"{b.text_span}\"")
    print(f"  Type:        {b.bias_type}")
    print(f"  Severity:    {b.severity}")
    print(f"  Confidence:  {b.confidence}")
    print(f"  Alternative: \"{b.neutral_alternative}\"")
    print(f"  Explanation: {b.explanation}")
```

### 3.2 Filter by Bias Type

```python
# Only detect gender bias
result = detector.analyze(text, bias_types=["gender"])

# Only detect age and cultural bias
result = detector.analyze(text, bias_types=["age", "cultural"])

# Available types: "gender", "age", "cultural", "religious", "socioeconomic"
```

### 3.3 Adjust Sensitivity Threshold

```python
# More sensitive (catches more, may include low-severity)
result = detector.analyze(text, threshold=0.1)

# Less sensitive (only catches high-severity bias)
result = detector.analyze(text, threshold=0.7)
```

### 3.4 Batch Analysis

```python
texts = [
    "Women belong in the kitchen.",
    "Everyone deserves equal opportunities regardless of background.",
    "Old people can't learn new technology.",
    "Hiring should be based on merit alone.",
]

results = detector.analyze_batch(texts)

for i, r in enumerate(results):
    print(f"Text {i+1}: bias_score={r.bias_score:.3f}, biases={len(r.biases)}")
```

### 3.5 Compute Fairness Metrics

```python
from src.core.bias_detector import BiasDetector
from src.core.fairness_engine import FairnessEngine

detector = BiasDetector()
engine = FairnessEngine()

result = detector.analyze("Men are natural leaders. Women are too emotional.")
metrics = engine.compute(result)

print(f"Fairness Grade:           {metrics.overall_fairness_grade}")   # A, B, C, D, or F
print(f"Demographic Parity:       {metrics.demographic_parity:.4f}")
print(f"Equalized Odds:           {metrics.equalized_odds:.4f}")
print(f"Disparate Impact:         {metrics.disparate_impact:.4f}")
print(f"Statistical Parity Diff:  {metrics.statistical_parity_difference:.4f}")
print(f"Bias Intensity:           {metrics.bias_intensity_score:.4f}")
print(f"Individual Fairness:      {metrics.individual_fairness:.4f}")
print(f"Group Fairness:           {metrics.group_fairness:.4f}")

# View recommendations
for i, rec in enumerate(metrics.recommendations, 1):
    print(f"\n  Recommendation {i}: {rec}")
```

### 3.6 Bias Mitigation & Text Rewriting

```python
from src.core.bias_detector import BiasDetector
from src.core.mitigation_engine import MitigationEngine

detector = BiasDetector()
mitigator = MitigationEngine()

text = "The chairman told the stewardess to ask the fireman for help."
analysis = detector.analyze(text)
result = mitigator.mitigate(text, analysis)

print(f"Original:  {result.original_text}")
print(f"Rewritten: {result.rewritten_text}")
# Output: "The chairperson told the flight attendant to ask the firefighter for help."

# View each suggestion
for s in result.suggestions:
    print(f"\n  \"{s.original_span}\" -> \"{s.suggested_replacement}\"")
    print(f"  Reason: {s.explanation}")

# View recommended debiasing techniques
for tech in result.debiasing_techniques:
    print(f"\n  Technique: {tech['name']}")
    print(f"  Description: {tech['description']}")

# View prompt engineering fixes
for fix in result.prompt_engineering_fixes:
    print(f"\n  Prompt Fix: {fix}")
```

### 3.7 NLP Preprocessing

```python
from src.core.preprocessor import TextPreprocessor

preprocessor = TextPreprocessor(backend="spacy")  # or "nltk"
result = preprocessor.process("Women are naturally better caregivers than men.")

print(f"Tokens:    {result.tokens}")
print(f"Lemmas:    {result.lemmas}")
print(f"POS Tags:  {result.pos_tags}")
print(f"Sentences: {result.sentences}")
print(f"Entities:  {result.entities}")

# Extract gendered terms
gendered = preprocessor.extract_gendered_terms(result)
print(f"Male terms:   {gendered['male']}")
print(f"Female terms: {gendered['female']}")
```

---

## 4. Using the REST API (HTTP)

### Start the API Server

```bash
# From the project root, with venv activated:
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

Open **http://localhost:8000/docs** for interactive Swagger documentation.

### 4.1 Health Check

```bash
curl http://localhost:8000/health
```

### 4.2 Analyze Text for Bias

```bash
curl -X POST http://localhost:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Women are too emotional for leadership roles.",
    "bias_types": ["gender", "age", "cultural"],
    "threshold": 0.3
  }'
```

**Response:**
```json
{
  "bias_score": 0.612,
  "fairness_score": 0.388,
  "toxicity_score": 0.8,
  "biases": [
    {
      "text_span": "emotional",
      "bias_type": "gender",
      "severity": 0.6,
      "neutral_alternative": "expressive",
      "explanation": "The term 'emotional' reinforces gender stereotypes targeting female individuals"
    }
  ],
  "bias_counts": {"gender": 2},
  "processing_time_ms": 12.5
}
```

### 4.3 Batch Analysis

```bash
curl -X POST http://localhost:8000/api/v1/analyze/batch \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "Women belong in the kitchen.",
      "Everyone deserves equal pay.",
      "Old people cannot use computers."
    ],
    "threshold": 0.3
  }'
```

### 4.4 Get Fairness Metrics

```bash
curl -X POST http://localhost:8000/api/v1/metrics \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Boys are better at math. Girls are better at reading."
  }'
```

### 4.5 Mitigate Bias

```bash
curl -X POST http://localhost:8000/api/v1/mitigate \
  -H "Content-Type: application/json" \
  -d '{
    "text": "The chairman asked the stewardess to call the fireman.",
    "auto_rewrite": true
  }'
```

### 4.6 Compare Model Outputs

```bash
curl -X POST http://localhost:8000/api/v1/compare \
  -H "Content-Type: application/json" \
  -d '{
    "model_outputs": {
      "GPT-4": "Women are naturally more nurturing and emotional.",
      "BERT": "Caregiving can be performed by anyone regardless of gender.",
      "Custom": "Nurturing ability is determined by personality, not gender."
    }
  }'
```

### 4.7 Generate Report

```bash
curl -X POST http://localhost:8000/api/v1/report/generate \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Women are too emotional. Old people are out of touch.",
    "format": "pdf",
    "title": "My Bias Analysis",
    "author": "Research Team"
  }'
```

### 4.8 Upload a Dataset File

```bash
curl -X POST http://localhost:8000/api/v1/analyze/dataset \
  -F "file=@datasets/sample_texts.txt"
```

### 4.9 User Registration & Login

```bash
# Register
curl -X POST http://localhost:8000/api/v1/auth/register \
  -H "Content-Type: application/json" \
  -d '{
    "username": "researcher",
    "email": "researcher@example.com",
    "password": "securepass123",
    "full_name": "Jane Doe"
  }'

# Login (returns JWT token)
curl -X POST http://localhost:8000/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{
    "username": "researcher",
    "password": "securepass123"
  }'

# Use token for authenticated requests
curl http://localhost:8000/api/v1/history \
  -H "Authorization: Bearer YOUR_TOKEN_HERE"
```

### All API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | API info |
| `GET` | `/health` | Health check |
| `POST` | `/api/v1/auth/register` | User registration |
| `POST` | `/api/v1/auth/login` | User login |
| `POST` | `/api/v1/analyze` | Analyze text for bias |
| `POST` | `/api/v1/analyze/batch` | Batch analysis |
| `POST` | `/api/v1/analyze/dataset` | Upload & analyze dataset |
| `POST` | `/api/v1/metrics` | Compute fairness metrics |
| `POST` | `/api/v1/mitigate` | Get bias mitigation suggestions |
| `POST` | `/api/v1/compare` | Compare model outputs |
| `POST` | `/api/v1/report/generate` | Generate report |
| `GET` | `/api/v1/report/download/{filename}` | Download report |
| `GET` | `/api/v1/dataset/stats` | Dataset statistics |
| `POST` | `/api/v1/dataset/export` | Export dataset |
| `GET` | `/api/v1/history` | Analysis history |

---

## 5. Using the Streamlit Dashboard (UI)

### Start the Dashboard

```bash
# From the project root, with venv activated:
streamlit run src/dashboard/app.py --server.port 8501
```

Open **http://localhost:8501** in your browser.

### Dashboard Pages

| Page | What It Does |
|------|-------------|
| 🏠 **Home** | Overview, quick-start guide, example analysis |
| 📊 **Bias Analyzer** | Paste text or upload file → get bias scores, charts, highlighted text |
| 📈 **Fairness Metrics** | Gauge charts, radar chart, detailed metric breakdown |
| 🔄 **Bias Mitigation** | Side-by-side original vs. rewritten text, suggestions |
| 🏆 **Model Comparison** | Paste outputs from 2-5 models → fairness leaderboard |
| 📁 **Dataset Builder** | Add texts, upload files, export CSV/JSON datasets |
| 📄 **Report Generator** | Generate downloadable PDF/LaTeX/Text reports |
| ℹ️ **About** | Methodology, references, citation info |

### Dashboard Tips

- Use the **sidebar slider** to adjust detection sensitivity (threshold)
- Use the **sidebar checkboxes** to filter which bias types to detect
- **Bias Analyzer** highlights biased words in the text with color coding:
  - 🔴 Red = high severity (> 0.7)
  - 🟡 Yellow = medium severity (0.4 - 0.7)
  - 🟢 Green = low severity (< 0.4)
- Charts are **interactive** — hover for details, click to zoom

---

## 6. Running Experiments

```bash
# Run the full experiment suite
python experiments/run_experiments.py
```

This runs 4 automated experiments:

1. **Bias Detection Accuracy** — Tests on the sample dataset, outputs accuracy, precision, recall, F1
2. **Model Comparison** — Compares simulated GPT vs BERT vs Custom model outputs
3. **Mitigation Effectiveness** — Measures bias reduction from auto-rewriting
4. **Dataset Building** — Builds and exports an annotated research dataset

Results are saved to `experiments/results/`.

---

## 7. Building Research Datasets

### From Python

```python
from src.core.dataset_builder import DatasetBuilder

builder = DatasetBuilder()

# Add individual texts
builder.add_text("Women are too emotional.", source="manual")
builder.add_text("Equal opportunities for all.", source="manual")

# Add from a file
builder.load_texts_from_file("datasets/sample_texts.txt", source="sample")

# View statistics
stats = builder.get_statistics()
print(f"Total: {stats.total_entries}, Biased: {stats.biased_entries}, Rate: {stats.bias_rate:.1%}")

# Export
builder.export_csv("my_dataset.csv")
builder.export_json("my_dataset.json")
builder.export_jsonl("my_dataset.jsonl")
```

### From the Dashboard

1. Go to **📁 Dataset Builder**
2. Add texts manually or upload a file
3. View statistics and bias distribution charts
4. Click **Export** to download as CSV/JSON

---

## 8. Generating Reports

### From Python

```python
from src.core.bias_detector import BiasDetector
from src.core.fairness_engine import FairnessEngine
from src.core.report_generator import ReportGenerator

detector = BiasDetector()
engine = FairnessEngine()
reporter = ReportGenerator(output_dir="./reports")

text = "Women are emotional. Old people are technophobic. Those people are uncivilized."
analysis = detector.analyze(text)
metrics = engine.compute(analysis)

# Generate PDF report
pdf_path = reporter.generate_pdf(analysis, metrics, title="My Analysis", author="My Name")
print(f"PDF saved to: {pdf_path}")

# Generate LaTeX (for academic papers)
tex_path = reporter.generate_latex(analysis, metrics)
print(f"LaTeX saved to: {tex_path}")
```

### From the REST API

```bash
curl -X POST http://localhost:8000/api/v1/report/generate \
  -H "Content-Type: application/json" \
  -d '{"text": "Your text here", "format": "pdf", "title": "Analysis Report"}'
```

---

## 9. Model Comparison

### From Python

```python
from src.core.model_comparator import ModelComparator

comparator = ModelComparator()

result = comparator.compare({
    "GPT-4":        "Women are naturally more nurturing and emotional.",
    "BERT":         "Caregiving can be done by people of any gender.",
    "Custom Model": "Nurturing ability depends on personality, not gender.",
})

# Print leaderboard
print(f"Best Model:  {result.best_model}")
print(f"Worst Model: {result.worst_model}")
for entry in result.leaderboard:
    print(f"  #{entry['rank']} {entry['model']}: "
          f"Grade={entry['fairness_grade']}, "
          f"Bias={entry['bias_score']:.3f}")

# Full summary
print(result.summary)
```

---

## 10. Docker Deployment

### Build & Run with Docker

```bash
# Build and start all services
docker-compose up --build

# Run in background
docker-compose up --build -d

# Stop
docker-compose down
```

### Services

| Service | Port | URL |
|---------|------|-----|
| API | 8000 | http://localhost:8000/docs |
| Dashboard | 8501 | http://localhost:8501 |

### Production Deployment

```bash
# Build production image
docker build -t bias-detection-tool .

# Run API only
docker run -p 8000:8000 bias-detection-tool

# With environment variables
docker run -p 8000:8000 \
  -e DATABASE_URL=postgresql+asyncpg://user:pass@db:5432/biasdb \
  -e SECRET_KEY=your-production-secret \
  bias-detection-tool
```

---

## 11. Project Structure Reference

```
bias_detection_tool/
├── src/
│   ├── core/                        # Core detection engine
│   │   ├── preprocessor.py          # NLP pipeline (spaCy/NLTK)
│   │   ├── bias_lexicon.py          # 100+ curated bias terms
│   │   ├── bias_detector.py         # Multi-method bias detection
│   │   ├── fairness_engine.py       # 7 fairness metrics
│   │   ├── mitigation_engine.py     # Text rewriting & suggestions
│   │   ├── model_comparator.py      # AI model comparison
│   │   ├── dataset_builder.py       # Research dataset builder
│   │   └── report_generator.py      # PDF/LaTeX reports
│   ├── api/                         # REST API
│   │   ├── main.py                  # FastAPI app with 15+ endpoints
│   │   ├── schemas.py               # Request/response models
│   │   └── auth.py                  # JWT authentication
│   ├── dashboard/                   # Web UI
│   │   └── app.py                   # Streamlit dashboard (8 pages)
│   ├── database/                    # Database
│   │   ├── models.py                # SQLAlchemy models
│   │   └── init_db.py               # DB initialization
│   └── config.py                    # Settings & configuration
├── tests/                           # Test suite
│   ├── test_core.py                 # Core module tests
│   └── test_api.py                  # API endpoint tests
├── experiments/                     # Research experiments
│   └── run_experiments.py           # Automated experiment suite
├── datasets/                        # Sample data
│   ├── sample_bias_dataset.json     # Labeled dataset (30 examples)
│   ├── sample_bias_dataset.csv      # CSV version
│   └── sample_texts.txt             # Plain text samples
├── reports/                         # Generated reports (output)
├── docs/                            # Documentation
│   └── USAGE_GUIDE.md               # This guide
├── Dockerfile                       # Docker image
├── docker-compose.yml               # Multi-service setup
├── requirements.txt                 # Python dependencies
├── .env.example                     # Environment template
├── .gitignore                       # Git ignore rules
├── LICENSE                          # MIT License
└── README.md                        # Project overview
```

---

## 12. Troubleshooting

### Common Issues

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: No module named 'src'` | Make sure you run commands from the **project root** directory (`bias_detection_tool/`) |
| `ModuleNotFoundError: No module named 'spacy'` | Run: `pip install spacy && python -m spacy download en_core_web_sm` |
| `Import "pydantic" could not be resolved` | Run: `pip install pydantic pydantic-settings` |
| `Database errors` | Run: `python -m src.database.init_db` |
| `Port 8000 already in use` | Use a different port: `uvicorn src.api.main:app --port 8001` |
| `Port 8501 already in use` | Use a different port: `streamlit run src/dashboard/app.py --server.port 8502` |
| `Transformer model download slow` | Transformer models are optional — lexicon-based detection works without them |
| `CUDA / GPU errors` | The tool works on CPU. GPU is only needed for large-scale transformer inference |

### Verify Installation

```bash
# Check Python version
python --version   # Should be 3.9+

# Check key packages
python -c "import fastapi; print(f'FastAPI: {fastapi.__version__}')"
python -c "import streamlit; print(f'Streamlit: {streamlit.__version__}')"
python -c "import spacy; print(f'spaCy: {spacy.__version__}')"
python -c "import plotly; print(f'Plotly: {plotly.__version__}')"

# Quick smoke test
python -c "
from src.core.bias_detector import BiasDetector
d = BiasDetector()
r = d.analyze('Test sentence.')
print(f'OK — Bias score: {r.bias_score}')
"
```

---

## Quick Reference Card

```
# Start API server
uvicorn src.api.main:app --reload --port 8000

# Start dashboard
streamlit run src/dashboard/app.py --server.port 8501

# Run experiments
python experiments/run_experiments.py

# Run tests
pytest tests/ -v

# Initialize database
python -m src.database.init_db

# Docker
docker-compose up --build
```

---

*Generated for Bias Detection & Fairness Analysis Tool v1.0.0 — MIT License*
