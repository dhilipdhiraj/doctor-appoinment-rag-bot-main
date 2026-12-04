import re
from pypdf import PdfReader
from langchain_core.messages import SystemMessage, HumanMessage

from src.llm import get_llm

# Created ONCE when the module loads (not on every upload)
_llm = get_llm()

# Words that show up in medical reports (ECG, blood tests, scans, prescriptions)
MEDICAL_TERMS = [
    "patient", "diagnosis", "hemoglobin", "haemoglobin", "wbc", "rbc",
    "platelet", "glucose", "cholesterol", "creatinine", "bilirubin",
    "ecg", "ekg", "qrs", "pr interval", "qt interval", "heart rate", "bpm",
    "blood pressure", "mri", "ct scan", "x-ray", "ultrasound", "radiology",
    "pathology", "specimen", "reference range", "hba1c", "thyroid", "tsh",
    "urine", "serum", "prescription", "dosage", "mg", "clinical",
    "doctor", "physician", "hospital", "lab report", "laboratory",
]

MIN_MEDICAL_HITS = 3   # how many different medical terms make a PDF "medical"

REPLIES = {
    "irrelevant": (
        "This PDF appears to be **irrelevant**. I can only help with medical "
        "documents such as ECG reports, blood test reports, scan reports or "
        "prescriptions."
    ),
    "unreadable": (
        "I couldn't read any text in this PDF. It may be a scanned image. "
        "Please upload a text-based PDF."
    ),
}


def extract_pdf_text(file, max_pages: int = 5) -> str:
    reader = PdfReader(file)
    pages = [(page.extract_text() or "") for page in reader.pages[:max_pages]]
    return "\n".join(pages).strip()


def _keyword_hits(text: str) -> int:
    lower = text.lower()
    return sum(
        1 for term in MEDICAL_TERMS
        if re.search(rf"\b{re.escape(term)}\b", lower)
    )


def check_pdf(file):
    """FAST step, no LLM. Returns (status, text).
    status is 'ok', 'irrelevant' or 'unreadable'."""
    text = extract_pdf_text(file)

    if not text:
        return "unreadable", ""

    if _keyword_hits(text) < MIN_MEDICAL_HITS:
        return "irrelevant", text

    return "ok", text


def stream_summary(text: str):
    """Yields the explanation piece by piece so it appears as it is written."""
    messages = [
        SystemMessage(content=(
            "You are a medical report assistant for CityCare Hospital. "
            "Explain this report in simple language in under 150 words: "
            "key values, anything outside the reference range, and a "
            "2-line summary. Do NOT give a diagnosis or treatment. End by "
            "advising the patient to consult a doctor."
        )),
        HumanMessage(content=text[:3000]),
    ]

    for chunk in _llm.stream(messages):
        piece = chunk.content
        if isinstance(piece, str) and piece:
            yield piece