# 📋 AI Medical Report Summarizer

> Turns discharge summaries and lab reports into a plain-language explanation for patients, a concise clinician summary and structured data.

[![tests](https://github.com/ibru8171/ai-medical-report-summarizer/actions/workflows/tests.yml/badge.svg)](https://github.com/ibru8171/ai-medical-report-summarizer/actions/workflows/tests.yml) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![Streamlit](https://img.shields.io/badge/UI-Streamlit-red) ![Claude](https://img.shields.io/badge/LLM-Claude-orange) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

![📋 AI Medical Report Summarizer screenshot](docs/screenshot.png)

## The problem it solves

Patients leave hospital with reports they cannot read, and clinicians spend time re-reading long
notes to find the diagnoses, medications, abnormal labs and follow-up actions. This tool extracts all of
that in seconds and explains it in everyday language.

## Features

- Paste text or upload **.txt / .pdf** reports (two fictional samples included).
- **Patient view**: plain-language explanation and next steps.
- **Clinician view**: short summary, diagnoses, vitals.
- **Structured data**: medications (name, dose, frequency), abnormal lab results with high/low status, JSON export.
- **Red flags** for markedly abnormal results.
- **Privacy**: masks names, MRN/IDs, date of birth, phone numbers, emails and addresses **before** text is sent to Claude, with a preview of the masked text.
- **Offline mode**: rule-based extraction of 15 common lab tests with reference ranges, vitals, medications, diagnoses and follow-up, plus an extractive summary.

## How it works

```
report ──► identifier masking ──► Claude structured output (Pydantic schema) ──► summary + data
   │                                         │ (unavailable / declined)
   └────────► rule-based extractor ◄─────────┘
               (lab ranges, vitals, medications, sections, extractive summary)
```

Claude returns a validated `ReportSummary` object (structured outputs), so the UI always receives
the same fields whether the result came from Claude or from the rules.

## Quick start

```bash
git clone https://github.com/ibru8171/ai-medical-report-summarizer.git
cd ai-medical-report-summarizer
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. **It works without any API key**: the machine-learning
and rule-based parts run fully offline.

### Turn on the Claude features (optional)

With Claude enabled, you get a true plain-language summary written for a patient, and extraction that handles any report layout.

Sign in once with the Anthropic CLI (`ant auth login`), **or** set an API key from
https://console.anthropic.com:

```bash
# macOS/Linux
export ANTHROPIC_API_KEY=sk-ant-...
# Windows PowerShell
$env:ANTHROPIC_API_KEY = "sk-ant-..."
```

| Variable | Default | Purpose |
|---|---|---|
| `CLAUDE_MODEL` | `claude-opus-5-5` | Claude model to use |
| `CLAUDE_EFFORT` | `medium` | Reasoning effort: `low`, `medium`, `high`, `xhigh`, `max` |
| `AI_OFFLINE` | unset | Set to `1` to force offline mode |

If Claude declines a request, the API retries it automatically on a fallback model (server-side
fallback). If Claude is unreachable, the app falls back to its built-in logic, so it never breaks.

## Run the tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Project structure

```
reportai/
  extractor.py   labs, vitals, medications, sections, identifier masking
  summarizer.py  Claude structured summary + offline fallback
  llm.py         Claude helper with offline fallback
samples/         fictional reports
app.py           Streamlit UI
tests/           pytest suite
```

## Data, safety and limitations

- Sample reports are **fictional**.
- Identifier masking is a best-effort safeguard, **not certified de-identification**. Check your
  local rules (HIPAA, DPDP Act, GDPR) and your data agreements before processing real records.
- Reference ranges are typical adult ranges; always check the lab's own ranges.
- Documentation aid only. It gives no medical advice and does not replace a clinician.

## License

MIT. See [LICENSE](LICENSE).
