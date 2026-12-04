"""Deterministic department checks used before sending questions to the LLM."""
import re
from src.db import get_departments

# Map common ways patients refer to supported specialties.
ALIASES = {
    "cardiology": ("cardiology", "cardiologist", "heart department"),
    "dermatology": ("dermatology", "dermatologist", "skin department"),
    "orthopedics": ("orthopedics", "orthopaedics", "orthopedic", "orthopaedic"),
    "neurology": ("neurology", "neurologist", "nerve department"),
}

# Explicitly unsupported departments must never be treated as bookable.
UNSUPPORTED = {
    "oncology": ("oncology", "oncologist", "cancer department"),
    "general medicine": ("general medicine", "general physician", "general medicine department"),
}

def _contains(text, phrase):
    return re.search(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])", text.lower()) is not None

def find_unavailable_department(question):
    text = question.lower()
    for department, aliases in UNSUPPORTED.items():
        if any(_contains(text, alias) for alias in aliases):
            return department.title()
    available = {d.lower() for d in get_departments()}
    for department, aliases in ALIASES.items():
        if department not in available:
            continue
        if any(_contains(text, alias) for alias in aliases):
            return None
    # Catch a specifically named department that is not in the live database.
    match = re.search(r"\b(?:department|specialty)\s+(?:of\s+)?([a-z][a-z ]{1,30})", text)
    if match:
        candidate = match.group(1).strip()
        if candidate not in available:
            return candidate.title()
    return None

def is_department_list_question(question):
    text = question.lower()
    return any(p in text for p in (
        "which departments", "list departments", "available departments",
        "what departments", "departments available", "department list",
        "what specialties", "which specialties",
    ))

def departments_reply():
    departments = get_departments()
    if not departments:
        return "No departments are currently configured."
    return "The departments currently available are: " + ", ".join(departments) + "."

def unavailable_reply(department):
    # Keep the retired department name out of all patient-facing replies.
    if department.strip().lower() == "general medicine":
        return (
            "Sorry, this department is not available at CityCare Hospital. "
            "Appointments cannot be booked for it. Please contact "
            "044-1234-5678 for further assistance."
        )
    return (
        f"Sorry, the {department} department is not available at CityCare Hospital. "
        "You cannot book an appointment for this department here. "
        "Please contact the hospital at 044-1234-5678 for further assistance."
    )
