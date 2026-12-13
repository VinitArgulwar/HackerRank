# HackerRank Orchestrate · Marketing Budget & Creative Agent

## Setup

1. Create and activate a Python virtual environment at the repository root:
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r code/requirements.txt
   ```

2. Configure your Gemini API key in `.env` at the repository root:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```

## Reproduce `output.csv` (500 Scored Cases)

```bash
.venv/bin/python code/main.py --mode test --workers 6 --resume --output output.csv
```

- Uses `gemini-3.7-flash` (with fallback to `gemini-3.1-flash-lite`) for tool-calling planning and VLM creative inspection.
- Caches image/video VLM inspections in `code/cache/creative_cache.json` keyed by `ad_id` and file signature.
- Saves per-case tool-call and verifier traces in `traces/<case_id>.json`.
- Writes token usage and cost breakdown to `code/evaluation/usage_report.md`.

## Run Hybrid Evaluator

```bash
.venv/bin/python code/evaluation/evaluate.py --input output.csv --mode test --workers 6 --output code/evaluation/evaluation.md
```

For local validation on the 37 worked sample cases:
```bash
.venv/bin/python code/main.py --mode sample --workers 4 --output output_sample.csv
.venv/bin/python code/evaluation/evaluate.py --input output_sample.csv --mode sample --workers 4 --output code/evaluation/evaluation.md
```
