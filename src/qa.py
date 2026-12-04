import re
import difflib

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)

from src.llm import get_llm
from src.retriever import get_retriever
from src.db import get_conn, get_departments


_llm = get_llm()
_retriever = get_retriever()


QA_PROMPT = """
You are the information assistant for CityCare Hospital.

The ONLY departments at this hospital are: {departments}.

Answer ONLY from the hospital context below.
Never mention, describe or offer any department or doctor
that is not in the context or in the department list above.

If the answer is not available in the context,
say you don't know and provide the hospital phone number:
044-1234-5678.

Never diagnose, give medical advice, or suggest medicines.

If the user describes an emergency such as chest pain,
trouble breathing, severe bleeding or unconsciousness,
tell them to call 108 or go to the Emergency Department immediately.

To book, cancel or reschedule appointments,
direct the user to the corresponding appointment tab.

Keep replies short, polite and friendly.

Context:
{context}
"""


# =====================================================
# SPECIALTY KEYWORDS
# Any specialty that is NOT in the doctors table is
# treated as "not available at our hospital".
# =====================================================

SPECIALTY_KEYWORDS = {
    "Oncology": ["oncolog", "cancer", "tumor", "tumour", "chemotherapy"],
    "Urology": ["urolog"],
    "Nephrology": ["nephrolog"],
    "Gastroenterology": ["gastroenterolog", "gastro"],
    "Pulmonology": ["pulmonolog"],
    "Endocrinology": ["endocrinolog"],
    "Psychiatry": ["psychiatr"],
    "Pediatrics": ["pediatric", "paediatric", "children's doctor"],
    "Gynecology": ["gynecolog", "gynaecolog", "obstetric"],
    "Ophthalmology": ["ophthalmolog"],
    "ENT": ["ent specialist", "ent doctor", "ent department"],
    "Dentistry": ["dentist", "dental"],
    "General Medicine": ["general medicine", "general physician"],
    "Cardiology": ["cardiolog", "heart specialist", "heart doctor"],
    "Dermatology": ["dermatolog", "skin specialist", "skin doctor"],
    "Orthopedics": ["orthopedic", "orthopaedic", "bone specialist", "bone doctor"],
    "Neurology": ["neurolog", "brain specialist", "brain doctor"],
}

# Words that mean "the patient wants a doctor / appointment".
# Includes common typos so "appoinment" or "tobook" still count.
INTENT_STEMS = [
    "book", "appoin", "appoint", "avail", "consult", "see a",
    "need a", "need an", "want", "visit", "doctor", "specialist",
    "department", "have", "there",
]

EMERGENCY_RE = re.compile(
    r"chest pain|breath|bleeding|unconscious|heart attack|stroke|emergency",
    re.IGNORECASE,
)

NAME_STOPWORDS = {
    "for", "in", "at", "who", "which", "to", "with", "available", "near",
    "the", "a", "an", "my", "is", "on", "from", "and", "or", "i", "you",
    "we", "me", "can", "do", "does", "are", "if", "about", "of", "that",
}


def _normalise(value):
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _has_intent(text):
    return any(stem in text for stem in INTENT_STEMS)


# =====================================================
# DATABASE HELPERS
# =====================================================

def _find_doctor(name):
    """Match 'Dr. Ravi', 'ravi kumar', 'Dr Ravi Kumar' to a registered doctor."""
    wanted = _normalise(name)
    wanted = re.sub(r"^dr\s+", "", wanted)
    if len(wanted) < 3:
        return None

    conn = get_conn()
    rows = conn.execute("SELECT name, specialty, fee FROM doctors").fetchall()
    conn.close()

    for row in rows:
        full = re.sub(r"^dr\s+", "", _normalise(row["name"]))
        if wanted == full or wanted in full.split() or wanted in full:
            return row
    return None


def _find_department(name):
    conn = get_conn()
    row = conn.execute(
        "SELECT specialty FROM doctors WHERE LOWER(specialty) = LOWER(?)",
        (name,),
    ).fetchone()
    conn.close()
    return row


def _is_registered(item, item_type):
    if item_type == "doctor":
        return _find_doctor(item)
    return _find_department(item)


# =====================================================
# IDENTIFY REQUESTED DOCTOR OR DEPARTMENT
# =====================================================

def _mentioned_specialty(text):
    """Return a specialty named in the text (typos tolerated), or None."""

    for specialty, stems in SPECIALTY_KEYWORDS.items():
        for stem in stems:
            if re.search(r"\b" + re.escape(stem), text):
                return specialty

    # typo tolerance: 'oncolgy' -> 'oncology'
    names = {s.lower(): s for s in SPECIALTY_KEYWORDS}
    for token in re.findall(r"[a-z]{6,}", text):
        close = difflib.get_close_matches(token, list(names), n=1, cutoff=0.82)
        if close:
            return names[close[0]]

    return None


def _requested_item(question):

    text = question.lower()

    # Emergencies always go to the normal flow (call 108 message)
    if EMERGENCY_RE.search(text):
        return None, None

    # 1) A doctor registered in the database
    conn = get_conn()
    doctors = conn.execute("SELECT name FROM doctors").fetchall()
    conn.close()

    for row in doctors:
        if _normalise(row["name"]) in _normalise(text):
            return row["name"], "doctor"

    # 2) A doctor written as "Dr. Name" (registered or not)
    match = re.search(
        r"\bdr\.?\s+([a-z][a-z .'-]{1,45}?)"
        r"(?=\s+(?:available|in|at|today|tomorrow|for|department|clinic|hospital)\b|[?.!,]|$)",
        question,
        re.IGNORECASE,
    )
    if match:
        candidate = match.group(1).strip(" .")
        if candidate.split()[0].lower() not in NAME_STOPWORDS:
            found = _find_doctor(candidate)
            return (found["name"] if found else "Dr. " + candidate), "doctor"

    # 3) A specialty
    specialty = _mentioned_specialty(text)

    if specialty:
        registered = _find_department(specialty)

        # Not in our database -> always "not available",
        # even when the message has no booking words at all
        if not registered:
            return specialty, "department"

        # In our database -> only answer directly for booking questions
        if _has_intent(text):
            return registered["specialty"], "department"

        return None, None

    # 4) "<something> department" that we do not have
    match = re.search(
        r"\b([a-z][a-z-]{2,30})\s+(?:department|specialty)\b",
        question,
        re.IGNORECASE,
    )
    if match:
        candidate = match.group(1).strip()
        if candidate.lower() not in NAME_STOPWORDS | {"our", "your", "this", "which", "what", "any", "that"}:
            registered = _find_department(candidate)
            return (registered["specialty"] if registered else candidate.title()), "department"

    return None, None


# =====================================================
# QUESTIONS ANSWERED DIRECTLY FROM THE DATABASE
# =====================================================

def _is_department_list_question(text):
    text = text.lower()
    return bool(
        re.search(r"\b(departments?|specialt(?:y|ies)|specialisations?|specializations?)\b", text)
        and re.search(r"\b(what|which|list|all|available|have|offer|show|tell)\b", text)
    )


def _is_doctor_list_question(text):
    text = text.lower()
    return bool(
        re.search(r"\bdoctors\b", text)
        and re.search(r"\b(what|which|list|all|available|have|show|tell)\b", text)
    )


def _departments_reply():
    items = get_departments()
    lines = "\n".join(f"{i}. {d}" for i, d in enumerate(items, 1))
    return (
        "We currently have these departments:\n\n"
        f"{lines}\n\n"
        "You can book an appointment in the 'Book appointment' tab."
    )


def _doctors_reply():
    conn = get_conn()
    rows = conn.execute(
        "SELECT name, specialty, fee FROM doctors ORDER BY specialty"
    ).fetchall()
    conn.close()
    lines = "\n".join(
        f"{i}. {r['name']} - {r['specialty']} (Rs. {r['fee']})"
        for i, r in enumerate(rows, 1)
    )
    return f"Our doctors:\n\n{lines}"


# =====================================================
# CALLBACK REQUESTS
# =====================================================

UNAVAILABLE_RE = re.compile(
    r"^Sorry, (?P<desc>.+?) is currently not available", re.IGNORECASE
)

NUDGE_TEXT = (
    "Please type your 10-digit mobile number (starting with 6, 7, 8 or 9) "
    "and we will contact you once it becomes available."
)


INVALID_PHONE_TEXT = (
    "That doesn't look like a valid 10-digit mobile number. "
    "Please enter it again."
)


def _unavailable_reply(item, item_type):
    description = item if item_type == "doctor" else f"The {item} department"
    return (
        f"Sorry, {description} is currently not available "
        "at our hospital. If you would like, please share "
        "your 10-digit mobile number. We can contact you "
        "once the doctor or department becomes available."
    )


def _save_callback(item, item_type, phone):
    conn = get_conn()
    conn.execute(
        """
        INSERT INTO callback_requests (requested_item, item_type, phone)
        VALUES (?, ?, ?)
        """,
        (item, item_type, phone),
    )
    conn.commit()
    conn.close()


def _pending_callback_item(history):
    """Read the unavailable doctor/department from our own last
    'not available' reply (works even if the user said 'yes' first)."""

    for message in reversed(history or []):
        if message.get("role") != "assistant":
            continue

        content = message["content"]
        match = UNAVAILABLE_RE.match(content)

        if match:
            desc = match.group("desc")
            dept = re.match(r"The (.+) department$", desc)
            if dept:
                return dept.group(1), "department"
            return desc, "doctor"

        if content in (NUDGE_TEXT, INVALID_PHONE_TEXT):
            continue

        break

    return None, None


# =====================================================
# MAIN CHATBOT ANSWER FUNCTION
# =====================================================

def handle_direct(question: str, history=None, handle_registered=True):
    """Answers that come straight from the database / callback flow.
    Returns (reply, sources), or None if the question needs the LLM."""

    recent = (history or [])[-8:]
    text = question.strip()

    # STEP 1: User is answering our callback offer
    pending_item, pending_type = _pending_callback_item(recent)

    if pending_item:

        phone = re.search(r"(?<!\d)(\d{10})(?!\d)", text)

        if phone and phone.group(1)[0] in "6789":
            _save_callback(pending_item, pending_type, phone.group(1))
            label = pending_item if pending_type == "doctor" else f"the {pending_item} department"
            return (
                f"Thank you. Your callback request for {label} "
                "has been recorded. Our hospital team will contact "
                "you when it becomes available.",
                ["callback_requests"],
            )

        if re.fullmatch(r"(?i)(yes|yeah|yep|ok|okay|sure|please|y)[ .!]*", text):
            return NUDGE_TEXT, ["callback_requests"]

        if re.fullmatch(r"(?i)(no|nope|no thanks|not now|nothing|n)[ .!]*", text):
            return "No problem. Is there anything else I can help you with?", []

        if re.fullmatch(r"[\d\s+-]{3,}", text):
            return INVALID_PHONE_TEXT, ["callback_requests"]

    # STEP 2: Specific doctor or department requested
    item, item_type = _requested_item(question)

    # STEP 3: Questions answered straight from the database
    if not item and _is_department_list_question(question):
        return _departments_reply(), ["doctors database"]

    if not item and _is_doctor_list_question(question):
        return _doctors_reply(), ["doctors database"]

    # STEP 4: Handle the specific doctor or department

    if item:

        registered = _is_registered(item, item_type)

        # 3a) Not in our database
        if not registered:
            return _unavailable_reply(item, item_type), ["doctors database"]

        # 3b) In our database
        # (the app can pass handle_registered=False so the booking
        #  agent deals with real doctors / departments)
        if not handle_registered:
            return None

        if item_type == "doctor":
            reply = (
                f"{registered['name']} is available at CityCare Hospital. "
                f"Department: {registered['specialty']}. "
                f"Consultation fee: Rs. {registered['fee']}. "
                "You can book in the 'Book appointment' tab."
            )
        else:
            conn = get_conn()
            docs = conn.execute(
                "SELECT name, fee FROM doctors WHERE LOWER(specialty) = LOWER(?)",
                (registered["specialty"],),
            ).fetchall()
            conn.close()
            names = ", ".join(f"{d['name']} (Rs. {d['fee']})" for d in docs)
            reply = (
                f"Yes, the {registered['specialty']} department is available "
                f"at CityCare Hospital. Doctor: {names}. "
                "You can book in the 'Book appointment' tab."
            )

        return reply, ["doctors database"]

    return None


def answer(question: str, history=None):

    direct = handle_direct(question, history)

    if direct:
        return direct

    recent = (history or [])[-8:]

    # STEP 5: Normal RAG question answering
    search_query = question

    if len(question.split()) < 6:
        previous_users = [
            m["content"] for m in recent if m.get("role") == "user"
        ]
        if previous_users:
            search_query = previous_users[-1] + " " + question

    docs = _retriever.invoke(search_query)

    context = "\n\n".join(d.page_content for d in docs)

    messages = [
        SystemMessage(
            content=QA_PROMPT.format(
                departments=", ".join(get_departments()),
                context=context,
            )
        )
    ]

    for message in recent:
        message_class = (
            HumanMessage if message["role"] == "user" else AIMessage
        )
        messages.append(message_class(content=message["content"]))

    messages.append(HumanMessage(content=question))

    reply = _llm.invoke(messages).content

    sources = []

    for document in docs:
        source = document.metadata.get("source", "unknown")
        section = document.metadata.get("section")
        label = f"{source} → {section}" if section else source
        if label not in sources:
            sources.append(label)

    return reply, sources