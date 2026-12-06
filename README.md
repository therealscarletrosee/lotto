# 🎰 Lottery Quantitative Research Platform

> **⚠️ CRITICAL DISCLAIMER**
> Lottery outcomes are **random and independent** events.
> This platform performs **statistical analysis and simulation only**.
> It does **NOT** guarantee or accurately predict future results.
> Use for educational and research purposes only. **Play responsibly.**

---

## Overview

A full-scale quantitative research platform for analyzing historical lottery data,
training statistical and deep-learning models, running Monte Carlo simulations,
and backtesting hypothetical strategies against real draw history.

### Features at a Glance

| Module | Capability |
|--------|-----------|
| Data Ingestion | CSV upload, manual entry, schema validation, deduplication |
| Feature Engineering | Sum, mean, variance, parity, gaps, consecutive count |
| Markov Chain | N-th order transition matrices for number relationships |
| K-Means Clustering | Auto-K via silhouette score, PCA visualization |
| Poisson Model | Inter-arrival rates, overdue scoring |
| LSTM Model | Temporal sequence learning (multi-hot encoding) |
| Hybrid Scorer | Weighted ensemble of all four signals |
| Monte Carlo Generator | 50,000+ candidates with structural constraints |
| Backtesting Engine | Rolling-window simulation with ROI metrics |
| Export | `.txt` and `.csv` download of top combinations |

---

## Project Structure

```
lottery_platform/
├── data/
│   ├── loader.py           # CSV + manual entry, schema validation
│   └── cleaner.py          # Date filtering, train/test split, integrity report
├── features/
│   └── feature_engineering.py   # Per-draw statistical features
├── models/
│   ├── markov_model.py     # N-th order Markov chain
│   ├── clustering.py       # K-Means with silhouette-based K selection
│   ├── poisson_model.py    # Poisson inter-arrival + overdue scores
│   └── lstm_model.py       # LSTM sequence model (TensorFlow/Keras)
├── generator/
│   └── combination_engine.py   # Monte Carlo + hybrid scoring
├── simulation/
│   └── backtester.py       # Rolling-window backtesting engine
├── ui/
│   └── app.py              # Streamlit main application
├── example_data.csv        # Sample draw history (Lotto 6/42)
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Clone / download the project

```bash
# Place all files in a directory named lottery_platform/
cd lottery_platform
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** TensorFlow may take a few minutes to install.
> On Apple Silicon Macs, use `tensorflow-macos` and `tensorflow-metal` instead.

### 4. Run the app

```bash
# From the lottery_platform/ root directory:
streamlit run ui/app.py
```

The app opens at `http://localhost:8501`.

---

## CSV Format

Your CSV must have exactly these three columns:

| Column | Type | Example |
|--------|------|---------|
| `game_name` | string | `Lotto 6/42` |
| `draw_date` | ISO date | `2024-03-15` |
| `numbers` | dash-separated ints | `3-15-22-31-38-42` |

Example:

```csv
game_name,draw_date,numbers
Lotto 6/42,2023-01-07,3-15-22-31-38-42
Lotto 6/42,2023-01-14,7-11-19-25-33-40
```

---

## Workflow Guide

1. **Load data** via the sidebar (Upload CSV, Manual Entry, or Example Dataset).
2. **Select game & date range** in the sidebar.
3. **Overview tab** — verify data integrity and explore recent draws.
4. **Analysis tab** — view frequency heatmaps, trends, and gap analysis.
5. **Models tab** — train Markov, Poisson, Clustering, and LSTM models.
6. **Generator tab** — set ensemble weights, run Monte Carlo generation.
7. **Backtest tab** — evaluate rolling-window strategy vs random baseline.
8. **Export tab** — download top combinations as `.txt` or `.csv`.

---

## Model Details

### Markov Chain
Builds a transition count matrix over the number pool from historical draw sequences.
N-th order captures longer dependency patterns at the cost of data sparsity.

### K-Means Clustering
Clusters draws by their feature vectors (sum, parity, range, etc.).
Optimal K is chosen by maximizing the silhouette score over a configurable range.
A new combination's "cluster conformity score" measures its distance to the
nearest historical cluster centroid.

### Poisson Inter-Arrival Model
Models each number's appearances as a Poisson process with rate
λ = (appearances) / (total draws). "Overdue score" = 1 − P(absent for k draws).

### LSTM Sequence Model
Architecture:
- Input: multi-hot encoded draws over a sliding window
- Embedding projection (Dense)
- Two stacked LSTM layers with dropout
- Output: sigmoid activation over the full number pool

**Important:** The LSTM is trained on purely random sequences. It will learn
to overfit the training noise and its test-set predictions are expected to
perform no better than chance. It is included for methodological completeness.

### Hybrid Scoring
```
Score = w_lstm × LSTM_prob + w_markov × Markov_prob
      + w_poisson × Poisson_prob + w_cluster × Cluster_score
```
Weights are configurable in the Generator tab and normalized to sum to 1.

---

## Responsible Use

This platform is intended for:
- Educational exploration of statistical modeling
- Understanding sequence models and clustering on real data
- Learning about Monte Carlo simulation and backtesting

It is **NOT** intended to:
- Improve anyone's odds of winning a lottery
- Serve as financial or gambling advice
- Constitute a system for professional betting

**Gambling can be addictive. Set strict budgets. Seek help if needed.**

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `streamlit` | Interactive web UI |
| `pandas` / `numpy` | Data processing |
| `scikit-learn` | K-Means, PCA, silhouette score |
| `tensorflow` | LSTM model (Keras) |
| `plotly` | Interactive charts |
| `scipy` | Poisson distribution |
| `joblib` | Model serialization |

---

## License

MIT License — free to use and modify for research and educational purposes.
