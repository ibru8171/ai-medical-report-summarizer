"""Summarizes clinical reports with Claude, falling back to rule-based extraction."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .extractor import (
    extract_diagnoses,
    extract_follow_up,
    extract_labs,
    extract_medications,
    extract_vitals,
    extractive_summary,
    redact_identifiers,
)
from .llm import generate_structured


class Medication(BaseModel):
    name: str
    dose: str = Field(description="Dose with unit, or 'not stated'")
    frequency: str = Field(description="How often it is taken, or 'not stated'")


class LabResult(BaseModel):
    test: str
    value: str = Field(description="Value with unit as written in the report")
    status: Literal["normal", "high", "low", "unknown"]


class ReportSummary(BaseModel):
    patient_friendly_summary: str = Field(
        description="3-5 sentences in plain language (reading age ~12) explaining the report"
    )
    clinician_summary: str = Field(description="2-3 sentence concise clinical summary")
    diagnoses: list[str]
    medications: list[Medication]
    abnormal_results: list[LabResult] = Field(description="Only results outside the normal range")
    vitals: list[str] = Field(description="Vital signs as 'Name: value'")
    follow_up_actions: list[str]
    red_flags: list[str] = Field(
        description="Findings that need prompt clinical attention; empty if none"
    )


SYSTEM_PROMPT = """You are a medical documentation assistant. You summarize clinical reports
(discharge summaries, lab reports, consultation notes) for patients and busy clinicians.
Rules:
- Use only information present in the report. Never invent values, diagnoses or medications.
- If something is not stated, leave the list empty or write 'not stated'.
- The patient-friendly summary must avoid jargon and must not give new medical advice
  beyond what the report says; tell the patient to ask their doctor about anything unclear.
- Flag as red flags only findings that clearly need prompt attention."""


def summarize_offline(text: str) -> ReportSummary:
    labs = extract_labs(text)
    abnormal = [
        LabResult(test=l.test, value=f"{l.value:g} {l.unit}", status=l.status)
        for l in labs if l.status != "normal"
    ]
    meds = [Medication(**m) for m in extract_medications(text)]
    diagnoses = extract_diagnoses(text)
    summary = extractive_summary(text)
    friendly = summary
    if abnormal:
        friendly += " Some test results were outside the usual range: " + ", ".join(
            f"{a.test} ({a.status})" for a in abnormal
        ) + "."
    friendly += " Please ask your doctor to explain anything that is unclear."
    red_flags = [
        f"{l.test} {l.value:g} {l.unit} is markedly outside the reference range {l.low:g}-{l.high:g}"
        for l in labs
        if (l.high and l.value > l.high * 1.5) or (l.low and l.value < l.low * 0.7)
    ]
    return ReportSummary(
        patient_friendly_summary=friendly,
        clinician_summary=summary,
        diagnoses=diagnoses,
        medications=meds,
        abnormal_results=abnormal,
        vitals=[f"{k}: {v}" for k, v in extract_vitals(text).items()],
        follow_up_actions=extract_follow_up(text),
        red_flags=red_flags,
    )


def summarize(text: str, redact: bool = True) -> tuple[ReportSummary, str]:
    """Return (summary, source) where source is 'Claude' or 'Rule-based'."""
    if not text.strip():
        raise ValueError("The report is empty.")
    outgoing = redact_identifiers(text) if redact else text
    result = generate_structured(
        SYSTEM_PROMPT,
        f"Summarize this clinical report:\n\n<report>\n{outgoing}\n</report>",
        ReportSummary,
    )
    if result is not None:
        return result, "Claude"
    return summarize_offline(text), "Rule-based"
