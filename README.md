# Bias Detection & Fairness Analysis Tool

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)

## Research-Grade AI Bias Detection System

A comprehensive, modular, and production-ready system for detecting **age bias**, **gender bias**, and **cultural bias** in text and AI-generated outputs. Designed for academic research (MSc/PhD level) and suitable for IEEE/ACM publication.

---

## Table of Contents

1. [Features](#features)
2. [Architecture](#architecture)
3. [Installation](#installation)
4. [Quick Start](#quick-start)
5. [API Documentation](#api-documentation)
6. [Dashboard](#dashboard)
7. [Bias Detection Methods](#bias-detection-methods)
8. [Fairness Metrics](#fairness-metrics)
9. [Model Comparison](#model-comparison)
10. [Dataset Builder](#dataset-builder)
11. [Research Report Generation](#research-report-generation)
12. [Deployment](#deployment)
13. [Citation](#citation)
14. [License](#license)

---

## Features

### Core Capabilities
- **Multi-dimensional Bias Detection**: Gender, age, cultural, religious, and socioeconomic bias
- **Multiple Detection Methods**: Lexicon-based, transformer-based, zero-shot classification
- **Fairness Metrics**: Demographic parity, equalized odds, disparate impact, statistical parity
- **Bias Scoring**: Intensity score, fairness score, toxicity score, stereotype strength index
- **Interactive Dashboard**: Real-time visualizations with Plotly and Streamlit
- **AI Model Comparison**: Compare bias across GPT, BERT, and custom models
- **Bias Mitigation**: Automatic rewriting, debiasing suggestions, prompt engineering fixes
- **Research Mode**: Dataset builder, academic report generation (PDF/LaTeX)
- **REST API**: Full-featured API for integration with chatbots, LLMs, and NLP pipelines
- **User Authentication**: JWT-based auth with analysis history tracking

### Technical Highlights
- Modular microservice architecture
- Docker-ready deployment
- PostgreSQL database with SQLAlchemy ORM
- HuggingFace Transformers integration
- Batch processing and real-time inference
- Research reproducibility standards

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    PRESENTATION LAYER                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │   Streamlit   │  │   REST API   │  │  Browser Plugin  │  │
│  │   Dashboard   │  │   (FastAPI)  │  │   (Extension)    │  │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────────┘  │
├─────────┼─────────────────┼─────────────────┼───────────────┤
│         └─────────────────┼─────────────────┘               │
│                    SERVICE LAYER                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │     Bias      │  │   Fairness   │  │    Mitigation    │  │
│  │   Detector    │  │    Engine    │  │     Engine       │  │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────────┘  │
│  ┌──────┴───────┐  ┌──────┴───────┐  ┌──────┴───────────┐  │
│  │    Model      │  │   Report     │  │    Dataset       │  │
│  │   Comparator  │  │  Generator   │  │    Builder       │  │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────────┘  │
├─────────┼─────────────────┼─────────────────┼───────────────┤
│                      NLP LAYER                               │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │  Preprocessor │  │  Transformers│  │   Lexicon DB     │  │
│  │  (spaCy/NLTK)│  │ (HuggingFace)│  │   (Bias Dicts)   │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
├─────────────────────────────────────────────────────────────┤
│                      DATA LAYER                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │  PostgreSQL   │  │    Redis     │  │   File Storage   │  │
│  │  (SQLAlchemy) │  │   (Cache)    │  │   (Datasets)     │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

---

## Installation

### Prerequisites
- Python 3.9+
- PostgreSQL (optional, SQLite fallback)
- Docker (optional, for containerized deployment)

### Local Setup

```bash
# Clone repository
git clone https://github.com/your-repo/bias-detection-tool.git
cd bias-detection-tool

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Download NLP models
python -m spacy download en_core_web_sm

# Set environment variables
cp .env.example .env
# Edit .env with your configuration

# Initialize database
python -m src.database.init_db

# Run the API server
uvicorn src.api.main:app --reload --port 8000

# Run the dashboard (in another terminal)
streamlit run src.dashboard.app:main -- --server.port 8501
```

### Docker Setup

```bash
docker-compose up --build
```

---

## Quick Start

```python
from src.core.bias_detector import BiasDetector
from src.core.fairness_engine import FairnessEngine

# Initialize detector
detector = BiasDetector()

# Analyze text for bias
text = "Women are naturally better at nurturing while men excel at leadership."
results = detector.analyze(text)

print(f"Bias Score: {results.bias_score}")
print(f"Detected Biases: {results.biases}")
print(f"Fairness Score: {results.fairness_score}")

# Get mitigation suggestions
from src.core.mitigation_engine import MitigationEngine
mitigator = MitigationEngine()
suggestions = mitigator.suggest(text, results)
print(f"Rewritten: {suggestions.rewritten_text}")
```

---

## API Documentation

Once the server is running, visit: `http://localhost:8000/docs`

### Key Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/analyze` | Analyze text for bias |
| POST | `/api/v1/analyze/batch` | Batch analysis |
| POST | `/api/v1/analyze/dataset` | Upload & analyze dataset |
| GET | `/api/v1/metrics/{analysis_id}` | Get fairness metrics |
| POST | `/api/v1/mitigate` | Get bias mitigation suggestions |
| POST | `/api/v1/compare` | Compare model outputs |
| POST | `/api/v1/report/generate` | Generate research report |
| POST | `/api/v1/auth/register` | User registration |
| POST | `/api/v1/auth/login` | User login |

---

## Citation

If you use this tool in your research, please cite:

```bibtex
@software{bias_detection_tool_2026,
  title={Bias Detection & Fairness Analysis Tool: A Research-Grade System for Multi-Dimensional Bias Detection in Text and AI Outputs},
  author={Your Name},
  year={2026},
  url={https://github.com/your-repo/bias-detection-tool},
  license={MIT}
}
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
