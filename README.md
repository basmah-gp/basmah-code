# BASMAH

**Detecting Organizational Knowledge Leakage Before It Reaches Generative AI**

BASMAH checks an employee's prompt before it is sent to a generative AI tool and decides **SAFE**, **WARN** or **BLOCK** using two tracks:

- **Track 1 – Explicit data:** detects passwords, API keys, IDs, IBANs and card numbers.
- **Track 2 – Semantic retrieval:** detects prompts derived from protected internal documents, even when paraphrased or translated (Arabic / English).

## Repository structure

| Folder | Content |
|---|---|
| `src/basma/` | Core system: text processing, retrieval, explicit detection, decision engine, incident log |
| `app/` | Web interface (Streamlit): employee page and admin pages |
| `eval/` | Evaluation: scoring, threshold tuning, metrics, reports and figures |
| `scripts/` | Helper scripts: model download, dataset validation, command-line check |
| `tests/` | Automated tests (pytest) |
| `configs/` | Selected method and thresholds (`final.yaml`) and keyword baseline |

## Run

```bash
pip install -r requirements.txt
pip install -e .
python scripts/download_models.py
python -m basma.text
python -m basma.retrieval all
streamlit run app/Home.py
```

Run the tests:

```bash
pytest
```

## Note
This repository contains the source code only. The project dataset (documents of a fictional company built for evaluation), the embedding models and the indexes are kept on the project's local machine and are not published here. All models run locally, and no document text leaves the machine.
