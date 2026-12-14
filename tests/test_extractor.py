import os
from pathlib import Path

os.environ["AI_OFFLINE"] = "1"

from reportai import extract_labs, extract_medications, extract_vitals, redact_identifiers, summarize

SAMPLES = Path(__file__).resolve().parent.parent / "samples"
DISCHARGE = (SAMPLES / "discharge_summary.txt").read_text(encoding="utf-8")
LAB = (SAMPLES / "lab_report.txt").read_text(encoding="utf-8")


def test_labs_and_status():
    labs = {l.test: l for l in extract_labs(DISCHARGE)}
    assert labs["Glucose"].value == 214 and labs["Glucose"].status == "high"
    assert labs["HbA1c"].status == "high"
    assert labs["Potassium"].status == "normal"
    assert {l.test: l.status for l in extract_labs(LAB)}["TSH"] == "high"


def test_vitals():
    vitals = extract_vitals(DISCHARGE)
    assert vitals["Blood pressure"] == "152/94"
    assert vitals["Heart rate"] == "98"


def test_medications():
    meds = {m["name"]: m for m in extract_medications(DISCHARGE)}
    assert set(meds) >= {"Amoxicillin", "Metformin", "Amlodipine", "Atorvastatin"}
    assert meds["Metformin"]["dose"] == "1000mg"
    assert "twice daily" in meds["Metformin"]["frequency"]


def test_redaction_keeps_clinical_values():
    redacted = redact_identifiers(DISCHARGE)
    for secret in ["John Sample", "00482917", "12/03/1961", "555-201-3344"]:
        assert secret not in redacted
    assert "152/94" in redacted and "214 mg/dL" in redacted


def test_offline_summary():
    summary, source = summarize(DISCHARGE)
    assert source == "Rule-based"
    assert any("pneumonia" in d.lower() for d in summary.diagnoses)
    assert any(r.test == "Glucose" for r in summary.abnormal_results)
    assert summary.follow_up_actions
