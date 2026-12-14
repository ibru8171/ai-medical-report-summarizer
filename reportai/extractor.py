"""Rule-based extraction from clinical text: labs, vitals, medications, diagnoses.

Works fully offline. It is also used to cross-check what the LLM returns.
Reference ranges are typical adult ranges; always check the lab's own ranges.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

# name: (regex alias, low, high, unit)
LAB_RANGES: dict[str, tuple[str, float, float, str]] = {
    "Hemoglobin": (r"h(?:a)?emoglobin|\bhgb\b|\bhb\b", 12.0, 17.5, "g/dL"),
    "WBC": (r"\bwbc\b|white (?:blood )?cell(?: count)?", 4.0, 11.0, "x10^9/L"),
    "Platelets": (r"platelets?|\bplt\b", 150, 450, "x10^9/L"),
    "Glucose": (r"(?:fasting )?(?:blood )?glucose|\bfbs\b", 70, 99, "mg/dL"),
    "HbA1c": (r"hba1c|a1c|glycated h(?:a)?emoglobin", 4.0, 5.6, "%"),
    "Creatinine": (r"creatinine", 0.6, 1.3, "mg/dL"),
    "Sodium": (r"sodium|\bna\b", 135, 145, "mmol/L"),
    "Potassium": (r"potassium|\bk\b", 3.5, 5.1, "mmol/L"),
    "LDL cholesterol": (r"\bldl\b(?: cholesterol)?", 0, 100, "mg/dL"),
    "HDL cholesterol": (r"\bhdl\b(?: cholesterol)?", 40, 100, "mg/dL"),
    "Triglycerides": (r"triglycerides?|\btg\b", 0, 150, "mg/dL"),
    "TSH": (r"\btsh\b", 0.4, 4.0, "mIU/L"),
    "ALT": (r"\balt\b|\bsgpt\b", 7, 56, "U/L"),
    "AST": (r"\bast\b|\bsgot\b", 10, 40, "U/L"),
    "CRP": (r"\bcrp\b|c-reactive protein", 0, 10, "mg/L"),
}

SECTION_HEADERS = r"(?:diagnos[ie]s|impression|assessment|medications?|discharge medications|" \
    r"plan|follow[- ]up|history|findings|labs?|laboratory|vitals?|allergies|instructions)"

_DOSE_UNITS = r"(?:mg|mcg|g|units?|iu|ml)"
_FREQ = r"(?:once|twice|three times|four times|daily|nightly|at night|every \d+ hours|" \
    r"q\d+h|od|bd|bid|tid|qid|prn|as needed|weekly|in the morning)"


@dataclass
class LabFinding:
    test: str
    value: float
    unit: str
    low: float
    high: float

    @property
    def status(self) -> str:
        if self.value < self.low:
            return "low"
        if self.value > self.high:
            return "high"
        return "normal"


def extract_labs(text: str) -> list[LabFinding]:
    findings, seen = [], set()
    for name, (alias, low, high, unit) in LAB_RANGES.items():
        pattern = rf"(?i)(?:{alias})\s*(?:\([^)]*\))?\s*[:=\-]?\s*(\d+(?:\.\d+)?)"
        match = re.search(pattern, text)
        if match and name not in seen:
            seen.add(name)
            findings.append(LabFinding(name, float(match.group(1)), unit, low, high))
    return findings


def extract_vitals(text: str) -> dict[str, str]:
    vitals = {}
    patterns = {
        "Blood pressure": r"(?i)(?:\bbp\b|blood pressure)\s*[:\-]?\s*(\d{2,3}\s*/\s*\d{2,3})",
        "Heart rate": r"(?i)(?:\bhr\b|heart rate|pulse)\s*[:\-]?\s*(\d{2,3})",
        "Temperature": r"(?i)(?:temp(?:erature)?)\s*[:\-]?\s*(\d{2,3}(?:\.\d)?\s*°?\s*[cf]?)",
        "SpO2": r"(?i)(?:spo2|o2 sat(?:uration)?|oxygen saturation)\s*[:\-]?\s*(\d{2,3}\s*%?)",
        "Respiratory rate": r"(?i)(?:\brr\b|respiratory rate)\s*[:\-]?\s*(\d{1,2})",
    }
    for name, pattern in patterns.items():
        match = re.search(pattern, text)
        if match:
            vitals[name] = re.sub(r"\s+", "", match.group(1))
    return vitals


def _section(text: str, header_regex: str) -> list[str]:
    """Lines under a header like 'Medications:' up to the next header or blank line."""
    lines = text.splitlines()
    out, capturing = [], False
    for line in lines:
        stripped = line.strip()
        header = re.match(rf"(?i)^\s*{header_regex}\s*:?\s*(.*)$", stripped)
        if header:
            capturing = True
            if header.group(1):
                out.append(header.group(1))
            continue
        if capturing:
            if not stripped or re.match(rf"(?i)^{SECTION_HEADERS}\s*:", stripped):
                if out:
                    break
                continue
            out.append(stripped.lstrip("-*•0123456789. ").strip())
    return [line for line in out if line]


def _is_lab_name(word: str) -> bool:
    return any(re.fullmatch(rf"(?i)(?:{alias})", word) for alias, *_ in LAB_RANGES.values())


def extract_medications(text: str) -> list[dict[str, str]]:
    """Medications with dose and frequency.

    Looks in a 'Medications' section first; falls back to scanning the whole
    text for '<Name> <dose><unit>' while skipping lab test names.
    """
    section = _section(text, r"(?:discharge |current |home )?(?:medications?|meds|rx|prescriptions?)")
    source = "\n".join(section) if section else text
    meds, seen = [], set()
    pattern = rf"(?i)\b([A-Z][a-zA-Z\-]+)\s+(\d+(?:\.\d+)?\s*{_DOSE_UNITS})\b[ ,]*((?:{_FREQ})[^\n,;.]*)?"
    for match in re.finditer(pattern, source):
        name = match.group(1).capitalize()
        if name.lower() in seen or name.lower() in {"take", "give", "dose", "total"} or _is_lab_name(name):
            continue
        seen.add(name.lower())
        meds.append({
            "name": name,
            "dose": match.group(2).replace(" ", ""),
            "frequency": (match.group(3) or "not stated").strip(),
        })
    return meds


def extract_diagnoses(text: str) -> list[str]:
    return _section(text, r"(?:diagnos[ie]s|discharge diagnos[ie]s|impression|assessment)")


def extract_follow_up(text: str) -> list[str]:
    return _section(text, r"(?:follow[- ]up|plan|instructions|discharge instructions)")


_KEY_TERMS = {
    "diagnosed", "admitted", "presented", "elevated", "abnormal", "improved", "worsening",
    "started", "stopped", "discharged", "pain", "infection", "fracture", "history", "positive",
    "negative", "recommend", "follow", "risk", "acute", "chronic", "treated",
}


def _prose_sentences(text: str) -> list[str]:
    """Sentences from narrative lines only (skips headers, lists, IDs and lab rows)."""
    sentences = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.endswith(":") or line[:1] in "-*•" or line.isupper():
            continue
        if re.match(r"(?i)^(patient|name|mrn|dob|phone|address|patient id)\b", line):
            continue
        line = re.sub(rf"(?i)^{SECTION_HEADERS}\s*:\s*", "", line)
        sentences += [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if len(s.split()) >= 5]
    return sentences


def extractive_summary(text: str, max_sentences: int = 3) -> str:
    """Pick the most informative sentences, kept in their original order."""
    sentences = _prose_sentences(text)
    if not sentences:
        return "No narrative text found; see the extracted results below."
    words = Counter(re.findall(r"[a-z]{4,}", text.lower()))

    def score(sentence: str) -> float:
        tokens = re.findall(r"[a-z]{4,}", sentence.lower())
        if not tokens:
            return 0.0
        base = sum(words[t] for t in tokens) / len(tokens)
        return base + 3 * sum(t in _KEY_TERMS for t in tokens) + 2 * bool(re.search(r"\d", sentence))

    ranked = sorted(range(len(sentences)), key=lambda i: score(sentences[i]), reverse=True)
    return " ".join(sentences[i] for i in sorted(ranked[:max_sentences]))


_PHI_PATTERNS = [
    (r"(?im)^(\s*(?:patient(?: name)?|name)\s*:\s*).+$", r"\1[NAME]"),
    (r"(?i)\b(MRN|medical record (?:no\.?|number)|patient id)\s*[:#]?\s*[\w-]+", r"\1: [ID]"),
    (r"(?i)\b(DOB|date of birth)\s*[:\-]?\s*[\w/.\- ,]+?(?=\n|$|;)", r"\1: [DOB]"),
    (r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]"),
    (r"(?<![\w.])(?:\+?\d{1,3}[\s-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?![\w.])", "[PHONE]"),
    (r"(?<![\w.])(?:\+91[\s-]?)?[6-9]\d{9}(?![\w.])", "[PHONE]"),
    (r"(?im)^(\s*address\s*:\s*).+$", r"\1[ADDRESS]"),
]


def redact_identifiers(text: str) -> str:
    """Mask common direct identifiers (name line, MRN, DOB, email, phone, address).

    A best-effort safeguard before text leaves the machine; it is not a
    certified de-identification method.
    """
    for pattern, replacement in _PHI_PATTERNS:
        text = re.sub(pattern, replacement, text)
    return text
