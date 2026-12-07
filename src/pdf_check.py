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

# --- used to decide: is this question about the uploaded report? ---

# If the question has one of these, it is about booking / the hospital.
BOOKING_WORDS = {
    "book", "booking", "appointment", "appointments", "cancel", "reschedule",
    "slot", "slots", "fee", "fees", "timing", "timings", "visiting",
    "insurance", "department", "departments", "availability", "available",
    "hospital", "history", "payment", "emergency",
}

# If the question has one of these, it is about the report.
REPORT_WORDS = {
    "report", "value", "values", "result", "results", "level", "levels",
    "range", "normal", "abnormal", "high", "low", "cbc", "test", "tests",
    "count", "reading", "readings", "sample", "pdf", "uploaded", "explain",
    "summary", "summarize", "summarise",
}

STOPWORDS = {
    "the", "and", "for", "are", "was", "what", "which", "who", "how", "when",
    "where", "why", "can", "you", "your", "have", "has", "had", "this",
    "that", "with", "from", "about", "tell", "give", "show", "please",
    "does", "not", "any", "all", "his", "her", "its", "our", "out", "get",
    "there", "me", "my", "is", "it", "of", "in", "on", "to", "a", "an",
}


def extract_pdf_text(file, max_pages: int = 5) -> str:
    reader = PdfReader(file)
    pages = []

    for page in reader.pages[:max_pages]:
        try:
            # layout mode keeps table rows (test name | value | range) together
            raw = page.extract_text(extraction_mode="layout") or ""
        except Exception:
            raw = page.extract_text() or ""
        pages.append(re.sub(r"[ \t]{3,}", "   ", raw))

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


def is_report_question(question: str, report_text: str) -> bool:
    """True if the question looks like it is about the uploaded report."""
    words = set(re.findall(r"[a-z]{2,}", question.lower()))

    if words & BOOKING_WORDS:
        return False

    if words & REPORT_WORDS:
        return True

    # otherwise: does the question mention a word that appears in the report?
    report_words = set(re.findall(r"[a-z]{3,}", report_text.lower()))
    return bool((words - STOPWORDS) & report_words)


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


def stream_answer(report_text: str, question: str):
    """Answers a question using ONLY the uploaded report text."""
    messages = [
        SystemMessage(content=(
            "You answer questions about ONE medical report. Use ONLY the "
            "report text you are given.\n"
            "Rules:\n"
            "1. Find the value(s) the user asks for and give them exactly as "
            "printed: number, unit and reference range.\n"
            "2. Quote the exact line from the report that contains the value, "
            "inside a code block.\n"
            "3. If the user asks for a panel such as CBC, list every test of "
            "that panel that appears in the report (hemoglobin, WBC, RBC, "
            "platelets, and so on).\n"
            "4. If the requested test is not in the report, say clearly that "
            "it is not in this report. Never guess or invent a number.\n"
            "5. You may say whether a value is inside or outside the printed "
            "reference range, but do NOT diagnose or advise treatment.\n"
            "6. Keep the answer short."
        )),
        HumanMessage(content=(
            f"REPORT TEXT:\n{report_text[:8000]}\n\n"
            f"QUESTION: {question}"
        )),
    ]

    for chunk in _llm.stream(messages):
        piece = chunk.content
        if isinstance(piece, str) and piece:
            yield piece