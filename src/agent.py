import re
import json
import difflib
from datetime import date, datetime, timedelta

from langchain_core.tools import tool
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
)

from src.llm import get_llm
from src.prompts import get_system_prompt
from src.retriever import get_retriever
from src.db import get_departments, get_conn

from src.tools import (
    check_availability as _check,
    book_appointment as _book,
    cancel_appointment as _cancel,
    reschedule_appointment as _resched,
)


_retriever = get_retriever()

# Hidden conversation state marker.
STATE_PATTERN = re.compile(
    r"<!--BOOKING_STATE:(.*?)-->",
    re.DOTALL
)


# --------------------------------------------------
# CONVERSATION STATE
# --------------------------------------------------

def _save_state(reply: str, state: dict) -> str:
    marker = json.dumps(state)
    return reply + f"\n\n<!--BOOKING_STATE:{marker}-->"


def _infer_state_from_text(history: list):
    """Safety net: if the hidden marker was lost (e.g. the UI stored the
    cleaned text), rebuild the booking state from what the assistant
    visibly asked in its last message."""

    last = None
    for message in reversed(history):
        if isinstance(message, AIMessage):
            last = _clean_message(message.content)
            break

    if not last:
        return None

    def find_slot_id():
        for message in reversed(history):
            if isinstance(message, AIMessage):
                found = re.search(r"Slot ID:\s*(\d+)", _clean_message(message.content))
                if found and "Please provide the patient's full name" in _clean_message(message.content) \
                        or (found and "Please verify your appointment details" in _clean_message(message.content)):
                    return int(found.group(1))
        return None

    if "Please provide the patient's full name" in last:
        found = re.search(r"Slot ID:\s*(\d+)", last)
        if found:
            return {"stage": "name", "slot_id": int(found.group(1)),
                    "patient_name": "", "phone": ""}

    if "Please enter the patient's 10-digit mobile number" in last \
            or "Please enter a valid 10-digit mobile number" in last:
        name = ""
        for message in reversed(history):
            if isinstance(message, AIMessage):
                found = re.search(r"Thank you, (.+?)\.", _clean_message(message.content))
                if found:
                    name = found.group(1)
                    break
        slot_id = find_slot_id()
        if slot_id and name:
            return {"stage": "phone", "slot_id": slot_id,
                    "patient_name": name, "phone": ""}

    if "Please verify your appointment details" in last \
            or "Please reply YES to confirm the appointment" in last:
        name = re.search(r"Patient:\s*(.+)", last)
        phone = re.search(r"Mobile Number:\s*(\d{10})", last)
        slot_id = re.search(r"Slot ID:\s*(\d+)", last) or None
        slot_id = int(slot_id.group(1)) if slot_id else find_slot_id()
        if name and phone and slot_id:
            return {"stage": "confirm", "slot_id": slot_id,
                    "patient_name": name.group(1).strip(),
                    "phone": phone.group(1)}

    return None


def _get_booking_state(history: list):
    """Return the booking state ONLY if the latest assistant message
    carries one. Older markers must never be revived: once a booking
    is finished or cancelled, the latest reply has no marker and the
    conversation is back to normal."""

    for message in reversed(history):

        if isinstance(message, AIMessage):

            match = STATE_PATTERN.search(str(message.content))

            if match:
                try:
                    return json.loads(match.group(1))
                except (json.JSONDecodeError, TypeError):
                    return None

            # no marker: try to rebuild it from the visible text
            return _infer_state_from_text(history)

    return None


def _clean_message(content):
    content = str(content)
    return STATE_PATTERN.sub("", content).strip()


# --------------------------------------------------
# HOSPITAL INFORMATION
# --------------------------------------------------

@tool
def search_hospital_info(query: str) -> str:
    """Search hospital information such as timings, fees, insurance and policies."""

    docs = _retriever.invoke(query)

    if not docs:
        return "No relevant hospital information was found."

    return "\n\n".join(doc.page_content for doc in docs)


# --------------------------------------------------
# CHECK APPOINTMENT AVAILABILITY
# --------------------------------------------------

@tool
def check_availability(specialty: str, date: str) -> list:
    """Return all available slots for a supported department."""

    supported_departments = {
        department.strip().lower()
        for department in get_departments()
    }

    if specialty.strip().lower() not in supported_departments:
        return []

    return _check(specialty, date)


# --------------------------------------------------
# CANCEL APPOINTMENT
# --------------------------------------------------

@tool
def cancel_appointment(appointment_id: int, phone: str) -> dict:
    """Cancel an appointment using appointment ID and phone."""

    return _cancel(appointment_id, phone)


# --------------------------------------------------
# RESCHEDULE APPOINTMENT
# --------------------------------------------------

@tool
def reschedule_appointment(
    appointment_id: int,
    phone: str,
    new_slot_id: int,
) -> dict:
    """Reschedule an existing appointment."""

    return _resched(appointment_id, phone, new_slot_id)


# --------------------------------------------------
# REGISTER LLM TOOLS
# Booking is deliberately handled by deterministic code,
# not by the LLM.
# --------------------------------------------------

TOOLS = [
    search_hospital_info,
    check_availability,
]

TOOL_MAP = {
    tool_obj.name: tool_obj
    for tool_obj in TOOLS
}

_llm = get_llm().bind_tools(TOOLS)


# --------------------------------------------------
# SLOT LIST PARSING
# --------------------------------------------------

def _parse_slots_from_message(content: str) -> list:

    slots = []

    pattern = re.compile(
        r"^\s*(\d+)\.\s+(\d{1,2}:\d{2})\s+—.*?"
        r"\|\s*Slot ID:\s*(\d+)",
        re.MULTILINE
    )

    for match in pattern.finditer(content):

        slots.append({
            "number": int(match.group(1)),
            "time": match.group(2),
            "slot_id": int(match.group(3)),
        })

    return slots


def _get_previous_slot_list(history: list) -> list:

    # The latest message is the user's current reply.
    for message in reversed(history[:-1]):

        if isinstance(message, AIMessage):

            content = _clean_message(message.content)
            slots = _parse_slots_from_message(content)

            if slots:
                return slots

            # Do not use an older slot list if a newer assistant
            # message has already moved the conversation elsewhere.
            return []

    return []


def _select_slot(user_message: str, slots: list):

    answer = user_message.strip().lower()

    # Match actual slot ID.
    id_match = re.search(
        r"\b(?:slot\s*id\s*)?(\d+)\b",
        answer
    )

    # Explicit slot number, e.g. "slot 10".
    explicit_number = re.search(
        r"\bslot\s+(\d+)\b",
        answer
    )

    if explicit_number:
        number = int(explicit_number.group(1))

        for slot in slots:
            if slot["number"] == number:
                return slot

    # Match time formats: 10:00, 10 am, 10AM.
    time_match = re.search(
        r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b",
        answer
    )

    if time_match:

        hour = int(time_match.group(1))
        minute = int(time_match.group(2) or "0")
        period = time_match.group(3)

        if period == "pm" and hour < 12:
            hour += 12

        elif period == "am" and hour == 12:
            hour = 0

        requested_time = f"{hour:02d}:{minute:02d}"

        for slot in slots:
            if slot["time"] == requested_time:
                return slot

    # Match an actual database slot ID.
    if id_match:
        requested_id = int(id_match.group(1))

        for slot in slots:
            if slot["slot_id"] == requested_id:
                return slot

    # A bare number is treated as a list number only if it
    # did not match an available time.
    if answer.isdigit():

        number = int(answer)

        for slot in slots:
            if slot["number"] == number:
                return slot

    return None


# --------------------------------------------------
# FETCH SELECTED SLOT DETAILS
# --------------------------------------------------

def _get_slot_details(slot_id: int):

    conn = get_conn()

    try:
        return conn.execute(
            """
            SELECT
                s.id AS slot_id,
                s.date,
                s.time,
                s.is_booked,
                d.name AS doctor,
                d.specialty,
                d.fee
            FROM slots s
            JOIN doctors d ON d.id = s.doctor_id
            WHERE s.id = ?
            """,
            (slot_id,)
        ).fetchone()

    finally:
        conn.close()


# --------------------------------------------------
# HANDLE BOOKING CONVERSATION
# --------------------------------------------------

def _handle_booking_state(
    history: list,
    state: dict,
    user_message: str
) -> str:

    stage = state.get("stage")

    if stage in ("name", "phone") and _norm(user_message) in (
        STOP_WORDS | {"cancel", "cancel booking"}
    ):
        return "Okay, I've stopped the booking. No appointment was booked."

    # ----------------------------------------------
    # PATIENT NAME
    # ----------------------------------------------

    if stage == "name":

        patient_name = user_message.strip()

        if len(patient_name) < 2 or patient_name.isdigit():

            return _save_state(
                "Please enter the patient's full name.",
                state
            )

        state["patient_name"] = patient_name
        state["stage"] = "phone"

        return _save_state(
            f"Thank you, {patient_name}.\n\n"
            "Please enter the patient's 10-digit mobile number.",
            state
        )

    # ----------------------------------------------
    # MOBILE NUMBER
    # ----------------------------------------------

    if stage == "phone":

        phone = re.sub(r"\D", "", user_message)

        if len(phone) != 10:

            return _save_state(
                "Please enter a valid 10-digit mobile number.",
                state
            )

        state["phone"] = phone

        slot = _get_slot_details(state["slot_id"])

        if slot is None:
            return "The selected slot could not be found. Please check availability again."

        if slot["is_booked"]:
            return (
                "Sorry, this appointment slot has already been booked. "
                "Please check availability again."
            )

        state["stage"] = "confirm"

        return _save_state(
            "Please verify your appointment details carefully.\n\n"
            "**Appointment Details**\n\n"
            f"Patient: {state['patient_name']}\n"
            f"Mobile Number: {state['phone']}\n"
            f"Doctor: {slot['doctor']}\n"
            f"Department: {slot['specialty']}\n"
            f"Date: {slot['date']}\n"
            f"Time: {slot['time']}\n"
            f"Consultation Fee: Rs. {slot['fee']}\n"
            f"Slot ID: {slot['slot_id']}\n\n"
            "**Your appointment is NOT booked yet.**\n\n"
            "Please reply YES to confirm your booking or NO to cancel.",
            state
        )

    # ----------------------------------------------
    # FINAL CONFIRMATION
    # ----------------------------------------------

    if stage == "confirm":

        answer = re.sub(
            r"[^a-z0-9 ]+",
            " ",
            user_message.lower()
        )

        answer = " ".join(answer.split())

        no_words = {
            "no",
            "no thanks",
            "cancel",
            "cancel booking",
            "do not book",
            "dont book",
        }

        yes_words = {
            "yes",
            "yes please",
            "confirm",
            "confirmed",
            "yes confirm",
            "yes confirmed",
            "confirm booking",
            "yes book it",
            "book it",
            "i confirm",
        }

        if answer in no_words:
            return "Your booking request has been cancelled. No appointment was booked."

        if answer not in yes_words:

            return _save_state(
                "Please reply YES to confirm the appointment or NO to cancel.",
                state
            )

        # Read slot details first, so the confirmation never depends
        # on which fields the booking tool happens to return.
        slot_info = _get_slot_details(int(state["slot_id"]))

        result = _book(
            state["patient_name"],
            state["phone"],
            int(state["slot_id"])
        )

        if not result.get("success"):

            return (
                "The appointment could not be booked.\n\n"
                f"Reason: {result.get('message', 'Unknown error')}\n\n"
                "Please check availability again."
            )

        doctor = result.get("doctor") or (slot_info["doctor"] if slot_info else "")
        department = result.get("department") or (slot_info["specialty"] if slot_info else "")
        date_ = result.get("date") or (slot_info["date"] if slot_info else "")
        time_ = result.get("time") or (slot_info["time"] if slot_info else "")
        fee = result.get("fee", slot_info["fee"] if slot_info else "")

        return (
            ":green-badge[Appointment Confirmed]\n\n"
            "**Your appointment has been successfully booked!**\n\n"
            f"Appointment ID: **{result['appointment_id']}**\n\n"
            f"Patient: {state['patient_name']}\n\n"
            f"Doctor: {doctor}\n\n"
            f"Department: {department}\n\n"
            f"Date: {date_}\n\n"
            f"Time: {time_}\n\n"
            f"Consultation Fee: Rs. {fee}\n\n"
            "Please save your appointment ID for future reference."
        )

    return "Please start your appointment booking again."


# --------------------------------------------------
# APPOINTMENT MANAGEMENT: HISTORY / CANCEL / RESCHEDULE
# Deterministic step-by-step flows (the LLM is not involved).
# --------------------------------------------------

STOP_WORDS = {
    "no", "stop", "exit", "quit", "back", "abort", "never mind",
    "nevermind", "no thanks", "leave it", "dont", "don t", "nothing",
}

YES_WORDS = {
    "yes", "y", "yes please", "confirm", "confirmed", "yes confirm",
    "yes confirmed", "i confirm", "ok", "okay", "sure", "do it",
    "yes cancel", "yes reschedule", "yes proceed", "proceed",
}

MANAGE_STAGES = ("h_", "c_", "r_")


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", text.lower()).split())


def _now_hhmm() -> str:
    return datetime.now().strftime("%H:%M")


def _extract_phone(text: str):
    found = re.search(r"(?<!\d)(\d{10})(?!\d)", text)
    return found.group(1) if found else None


def _weekday(day_iso: str) -> str:
    try:
        return datetime.strptime(day_iso, "%Y-%m-%d").strftime("%a")
    except ValueError:
        return ""


def _status_label(status) -> str:
    value = str(status or "").lower()
    if value == "cancelled":
        return "Cancelled"
    if value == "rescheduled":
        return "Rescheduled"
    return "Confirmed"


def _fetch_appointments(phone: str) -> list:

    conn = get_conn()

    try:
        rows = conn.execute(
            """
            SELECT
                a.id AS appointment_id,
                a.patient_name,
                a.status,
                s.id AS slot_id,
                s.date,
                s.time,
                d.id AS doctor_id,
                d.name AS doctor,
                d.specialty,
                d.fee
            FROM appointments a
            JOIN slots s ON s.id = a.slot_id
            JOIN doctors d ON d.id = s.doctor_id
            WHERE a.phone = ?
            ORDER BY s.date DESC, s.time DESC, a.id DESC
            """,
            (phone,)
        ).fetchall()

        return [dict(row) for row in rows]

    finally:
        conn.close()


def _mark_rescheduled(appointment_id: int) -> None:
    """The reschedule tool cancels the old booking; label it clearly."""

    conn = get_conn()

    try:
        conn.execute(
            "UPDATE appointments SET status = 'rescheduled' WHERE id = ?",
            (appointment_id,)
        )
        conn.commit()
    finally:
        conn.close()


def _is_upcoming(row: dict) -> bool:
    today = date.today().isoformat()
    return row["date"] > today or (
        row["date"] == today and row["time"] > _now_hhmm()
    )


def _upcoming_confirmed(phone: str) -> list:

    rows = [
        row for row in _fetch_appointments(phone)
        if str(row["status"]).lower() == "confirmed" and _is_upcoming(row)
    ]

    rows.sort(key=lambda row: (row["date"], row["time"]))

    return rows


def _open_dates(doctor_id: int, days_ahead: int = 7) -> list:
    """Dates (next 7 days) on which the doctor still has FREE future slots."""

    today = date.today().isoformat()
    last_day = (date.today() + timedelta(days=days_ahead)).isoformat()

    conn = get_conn()

    try:
        rows = conn.execute(
            """
            SELECT date, COUNT(*) AS free_slots
            FROM slots
            WHERE doctor_id = ?
              AND is_booked = 0
              AND date <= ?
              AND (date > ? OR (date = ? AND time > ?))
            GROUP BY date
            ORDER BY date
            """,
            (doctor_id, last_day, today, today, _now_hhmm())
        ).fetchall()

        return [dict(row) for row in rows]

    finally:
        conn.close()


def _open_slots(doctor_id: int, day_iso: str) -> list:
    """Only FREE slots that are still in the future."""

    today = date.today().isoformat()

    conn = get_conn()

    try:
        rows = conn.execute(
            """
            SELECT
                s.id AS slot_id, s.date, s.time,
                d.name AS doctor, d.specialty, d.fee
            FROM slots s
            JOIN doctors d ON d.id = s.doctor_id
            WHERE s.doctor_id = ?
              AND s.date = ?
              AND s.is_booked = 0
              AND (s.date > ? OR s.time > ?)
            ORDER BY s.time
            """,
            (doctor_id, day_iso, today, _now_hhmm())
        ).fetchall()

        return [dict(row) for row in rows]

    finally:
        conn.close()


def _parse_date_choice(text: str, dates: list):
    """Accepts a list number, 'today', 'tomorrow', YYYY-MM-DD,
    DD/MM/YYYY or DD/MM."""

    answer = text.strip().lower()
    today = date.today()

    if answer.isdigit() and 1 <= int(answer) <= len(dates):
        return dates[int(answer) - 1]

    if "day after" in answer:
        candidate = today + timedelta(days=2)
    elif "tomorrow" in answer:
        candidate = today + timedelta(days=1)
    elif "today" in answer:
        candidate = today
    else:
        candidate = None

        iso = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", answer)
        dmy = re.search(r"(\d{1,2})[/.-](\d{1,2})(?:[/.-](\d{2,4}))?", answer)

        try:
            if iso:
                candidate = date(int(iso.group(1)), int(iso.group(2)), int(iso.group(3)))
            elif dmy:
                year = int(dmy.group(3)) if dmy.group(3) else today.year
                if year < 100:
                    year += 2000
                candidate = date(year, int(dmy.group(2)), int(dmy.group(1)))
        except ValueError:
            candidate = None

    return candidate.isoformat() if candidate else None


# --------------------------------------------------
# INTENT DETECTION
# --------------------------------------------------

# Words the intent detection relies on. Typos of these are corrected
# (e.g. "appoinment" -> "appointment", "histroy" -> "history").
_KEY_WORDS = ["appointment", "appointments", "history", "reschedule"]


def _fix_typos(text: str) -> str:
    """Correct common misspellings of the key words, so that a typo does
    not push the message to the LLM (which may invent an answer)."""

    fixed = []

    for word in text.split():

        core = re.sub(r"[^a-z]", "", word)

        if len(core) >= 6:
            match = difflib.get_close_matches(core, _KEY_WORDS, n=1, cutoff=0.75)
            if match:
                word = word.replace(core, match[0])

        fixed.append(word)

    return " ".join(fixed)


def _detect_manage_intent(message: str):

    text = _fix_typos(message.lower())

    # questions about the policy are answered from the hospital documents
    if re.search(r"\b(policy|charges?|fees?|refund|rules?|how (do|can|to)|can i)\b", text):
        return None

    if (
        re.search(r"\b(re-?schedul\w*|postpone|prepone)\b", text)
        or re.search(
            r"\b(change|move|shift|modify|edit)\b.*\b(appointment|booking|slot)\b",
            text
        )
    ):
        return "resched"

    if re.search(r"\bcancel\b", text):
        return "cancel"

    if (
        re.search(r"\bhistory\b", text)
        or re.search(r"\bmy\s+(appointments?|bookings?)\b", text)
        or re.search(r"\b(appointments?|bookings?)\s+(status|details|list)\b", text)
        or re.search(r"\b(show|view|see|list|check|give)\b.*\b(appointments?|bookings?)\b", text)
        or re.search(r"\bcancell?ed\b.*\b(appointments?|bookings?)\b", text)
        or re.search(r"\bconfirmed\b.*\b(appointments?|bookings?)\b", text)
        or re.search(r"\bi\s+(already\s+)?have\b.*\b(appointments?|bookings?)\b", text)
        or re.search(r"\bappointment\s+id\b", text)
    ):
        return "history"

    return None


def _history_filter(message: str):

    text = message.lower()

    wants_cancelled = bool(re.search(r"\bcancell?ed\b", text))
    wants_confirmed = bool(re.search(r"\bconfirmed\b", text))

    if wants_cancelled and not wants_confirmed:
        return "Cancelled"

    if wants_confirmed and not wants_cancelled:
        return "Confirmed"

    return None


# --------------------------------------------------
# RENDERING
# --------------------------------------------------

def _render_history(rows: list, status_filter=None) -> str:

    counts = {"Confirmed": 0, "Cancelled": 0, "Rescheduled": 0}

    for row in rows:
        counts[_status_label(row["status"])] += 1

    if status_filter:
        rows = [r for r in rows if _status_label(r["status"]) == status_filter]

    if not rows:
        return f"You have no {status_filter.lower()} appointments."

    lines = [
        "| ID | Patient | Doctor | Department | Date | Time | Status |",
        "|---|---|---|---|---|---|---|",
    ]

    for row in rows:
        lines.append(
            f"| {row['appointment_id']} | {row['patient_name']} | "
            f"{row['doctor']} | {row['specialty']} | {row['date']} | "
            f"{row['time']} | {_status_label(row['status'])} |"
        )

    title = (
        f"**Your {status_filter.lower()} appointments**"
        if status_filter else "**Your appointment history**"
    )

    return (
        f"{title}\n\n"
        + "\n".join(lines)
        + f"\n\nConfirmed: {counts['Confirmed']} | "
        f"Cancelled: {counts['Cancelled']}"
        + (f" | Rescheduled: {counts['Rescheduled']}" if counts["Rescheduled"] else "")
        + "\n\nYou can say **cancel appointment** or "
        "**reschedule appointment** to change an upcoming booking."
    )


def _describe(row: dict) -> str:
    return (
        f"**Appointment ID {row['appointment_id']}** — {row['doctor']} "
        f"({row['specialty']}), {row['date']} ({_weekday(row['date'])}) "
        f"at {row['time']} — Patient: {row['patient_name']}"
    )


def _slot_lines(slots: list) -> str:
    return "\n".join(
        f"{index}. {slot['time']} — {slot['doctor']} "
        f"({slot['specialty']}), {slot['date']}, Rs. {slot['fee']} "
        f"| Slot ID: {slot['slot_id']}"
        for index, slot in enumerate(slots, start=1)
    )


# --------------------------------------------------
# START A FLOW
# --------------------------------------------------

def _start_manage_flow(intent: str, message: str) -> str:

    stage = {"history": "h_phone", "cancel": "c_phone", "resched": "r_phone"}[intent]

    state = {
        "stage": stage,
        "filter": _history_filter(message) if intent == "history" else None,
    }

    phone = _extract_phone(message)

    if phone:
        return _after_phone(state, phone)

    prompts = {
        "history": "Sure! Please enter the 10-digit mobile number used for booking to see your appointment history.",
        "cancel": "Sure, I can cancel an appointment for you. Please enter the 10-digit mobile number used for booking.",
        "resched": "Sure, I can reschedule an appointment for you. Please enter the 10-digit mobile number used for booking.",
    }

    return _save_state(prompts[intent], state)


def _after_phone(state: dict, phone: str) -> str:

    flow = state["stage"][0]          # h, c or r

    state["phone"] = phone

    if flow == "h":

        rows = _fetch_appointments(phone)

        if not rows:
            return (
                f"I couldn't find any appointments for {phone}. "
                "Please check the number, or say **book appointment** to make one."
            )

        return _render_history(rows, state.get("filter"))

    upcoming = _upcoming_confirmed(phone)

    if not upcoming:
        return (
            "You have no upcoming confirmed appointments for this number "
            "to " + ("cancel" if flow == "c" else "reschedule") + "."
        )

    state["stage"] = "c_pick" if flow == "c" else "r_pick"
    state["ids"] = [row["appointment_id"] for row in upcoming]

    listing = "\n\n".join(_describe(row) for row in upcoming)

    if flow == "c":
        instruction = (
            "Please reply with the **Appointment ID** you want to cancel "
            "(you can give more than one, e.g. \"6 and 4\"), or type "
            "**all**. Type **stop** to leave it."
        )
    else:
        instruction = (
            "Please reply with the **Appointment ID** you want to "
            "reschedule. Type **stop** to leave it."
        )

    return _save_state(
        f"Here are your upcoming appointments:\n\n{listing}\n\n{instruction}",
        state
    )


# --------------------------------------------------
# CONTINUE A FLOW
# --------------------------------------------------

def _handle_manage_state(state: dict, user_message: str) -> str:

    stage = state["stage"]
    text = _norm(user_message)

    if text in STOP_WORDS:
        return "Okay, I've stopped. No changes were made. How else can I help you?"

    # ---------------- mobile number ----------------

    if stage in ("h_phone", "c_phone", "r_phone"):

        phone = _extract_phone(user_message) or (
            re.sub(r"\D", "", user_message)
            if len(re.sub(r"\D", "", user_message)) == 10 else None
        )

        if not phone:
            return _save_state(
                "Please enter a valid 10-digit mobile number.",
                state
            )

        return _after_phone(state, phone)

    phone = state.get("phone", "")

    upcoming = {row["appointment_id"]: row for row in _upcoming_confirmed(phone)}

    # ---------------- cancel: pick ----------------

    if stage == "c_pick":

        chosen = []

        if re.search(r"\ball\b", text):
            chosen = [i for i in state.get("ids", []) if i in upcoming]
        else:
            numbers = [int(n) for n in re.findall(r"\d+", user_message)]

            for number in numbers:
                if number in upcoming and number not in chosen:
                    chosen.append(number)

            if not chosen and len(numbers) == 1:
                order = state.get("ids", [])
                if 1 <= numbers[0] <= len(order) and order[numbers[0] - 1] in upcoming:
                    chosen = [order[numbers[0] - 1]]

        if not chosen:
            return _save_state(
                "I couldn't match that to your upcoming appointments. "
                "Please reply with one of the Appointment IDs listed above, "
                "or type **stop**.",
                state
            )

        state["selected"] = chosen
        state["stage"] = "c_confirm"

        details = "\n\n".join(_describe(upcoming[i]) for i in chosen)

        return _save_state(
            f"You are about to **cancel**:\n\n{details}\n\n"
            "Reply **YES** to cancel, or **NO** to keep the appointment.",
            state
        )

    # ---------------- cancel: confirm ----------------

    if stage == "c_confirm":

        if text not in YES_WORDS:
            return _save_state(
                "Please reply **YES** to cancel the appointment or **NO** to keep it.",
                state
            )

        lines = []

        for appointment_id in state.get("selected", []):

            result = _cancel(int(appointment_id), phone)

            if result.get("success"):
                lines.append(f"✅ Appointment ID {appointment_id} has been cancelled.")
            else:
                lines.append(
                    f"⚠️ Appointment ID {appointment_id} could not be cancelled: "
                    f"{result.get('message', 'Unknown error')}"
                )

        return (
            "\n\n".join(lines)
            + "\n\nThe slot is now free for other patients. "
            "Say **my appointments** to see your updated history."
        )

    # ---------------- reschedule: pick appointment ----------------

    if stage == "r_pick":

        numbers = [int(n) for n in re.findall(r"\d+", user_message)]

        chosen = next((n for n in numbers if n in upcoming), None)

        if chosen is None and len(numbers) == 1:
            order = state.get("ids", [])
            if 1 <= numbers[0] <= len(order) and order[numbers[0] - 1] in upcoming:
                chosen = order[numbers[0] - 1]

        if chosen is None:
            return _save_state(
                "I couldn't match that to your upcoming appointments. "
                "Please reply with one Appointment ID from the list above, "
                "or type **stop**.",
                state
            )

        row = upcoming[chosen]
        dates = _open_dates(row["doctor_id"])

        if not dates:
            return (
                f"Sorry, {row['doctor']} has no free slots in the next 7 days, "
                "so this appointment can't be rescheduled right now. "
                "Your current appointment is unchanged."
            )

        state["appointment_id"] = chosen
        state["doctor_id"] = row["doctor_id"]
        state["dates"] = [d["date"] for d in dates]
        state["stage"] = "r_date"

        date_lines = "\n".join(
            f"{index}. {d['date']} ({_weekday(d['date'])}) — {d['free_slots']} free slots"
            for index, d in enumerate(dates, start=1)
        )

        return _save_state(
            f"Rescheduling:\n\n{_describe(row)}\n\n"
            f"{row['doctor']} has free slots on these dates:\n\n{date_lines}\n\n"
            "Please reply with the number or the date you prefer "
            "(for example 1, tomorrow or 2026-12-06), or type **stop**.",
            state
        )

    # ---------------- reschedule: date ----------------

    if stage == "r_date":

        chosen_date = _parse_date_choice(user_message, state.get("dates", []))

        if chosen_date is None or chosen_date not in state.get("dates", []):
            return _save_state(
                "That date has no free slots with this doctor. "
                "Please choose one of the dates listed above.",
                state
            )

        slots = _open_slots(state["doctor_id"], chosen_date)

        if not slots:
            return _save_state(
                "No free slots are left on that date. "
                "Please choose another date from the list.",
                state
            )

        state["new_date"] = chosen_date
        state["slots"] = [
            {"number": index, "time": slot["time"], "slot_id": slot["slot_id"]}
            for index, slot in enumerate(slots, start=1)
        ]
        state["stage"] = "r_slot"

        return _save_state(
            f"Free slots on {chosen_date}:\n\n{_slot_lines(slots)}\n\n"
            "Please tell me which time you prefer (for example 10:30), "
            "or type **stop**.",
            state
        )

    # ---------------- reschedule: slot ----------------

    if stage == "r_slot":

        selected = _select_slot(user_message, state.get("slots", []))

        if selected is None:
            return _save_state(
                "I couldn't match that time. Please choose one of the "
                "free slots listed above.",
                state
            )

        slot = _get_slot_details(selected["slot_id"])

        if slot is None or slot["is_booked"]:
            return (
                "Sorry, that slot has just been booked by someone else. "
                "Please say **reschedule appointment** to see the latest free slots."
            )

        old = upcoming.get(state.get("appointment_id"))

        if old is None:
            return "That appointment can no longer be rescheduled."

        state["new_slot_id"] = slot["slot_id"]
        state["stage"] = "r_confirm"

        return _save_state(
            "Please confirm the change:\n\n"
            f"**From:** {old['date']} at {old['time']}\n\n"
            f"**To:** {slot['date']} at {slot['time']} with {slot['doctor']} "
            f"({slot['specialty']})\n\n"
            "Reply **YES** to reschedule, or **NO** to keep your current appointment.",
            state
        )

    # ---------------- reschedule: confirm ----------------

    if stage == "r_confirm":

        if text not in YES_WORDS:
            return _save_state(
                "Please reply **YES** to reschedule or **NO** to keep your current appointment.",
                state
            )

        slot = _get_slot_details(int(state["new_slot_id"]))

        if slot is None or slot["is_booked"]:
            return (
                "Sorry, that slot has just been booked by someone else. "
                "Your current appointment is unchanged. "
                "Say **reschedule appointment** to pick another slot."
            )

        result = _resched(
            int(state["appointment_id"]),
            phone,
            int(state["new_slot_id"])
        )

        if not result.get("success"):
            return (
                "The appointment could not be rescheduled.\n\n"
                f"Reason: {result.get('message', 'Unknown error')}"
            )

        _mark_rescheduled(int(state["appointment_id"]))

        return (
            ":green-badge[Appointment Rescheduled]\n\n"
            "**Your appointment has been rescheduled.**\n\n"
            f"New Appointment ID: **{result.get('appointment_id', '')}**\n\n"
            f"Doctor: {slot['doctor']}\n\n"
            f"Date: {slot['date']}\n\n"
            f"Time: {slot['time']}\n\n"
            "Your previous slot has been released."
        )

    return "Please start again by saying **my appointments**, **cancel appointment** or **reschedule appointment**."


MANAGE_PROMPT_NOTE = """

IMPORTANT: Patients can see their appointment history, cancel and
reschedule appointments right here in the chat. If they ask, tell them to
type "my appointments", "cancel appointment" or "reschedule appointment".
You must NEVER cancel, reschedule or book anything yourself, and you must
NEVER print JSON or tool calls. Only mention doctors and departments that
exist in the hospital database.
"""


# --------------------------------------------------
# CHAT FUNCTION
# --------------------------------------------------

def chat(history: list) -> str:

    latest_user_message = ""

    for message in reversed(history):

        if isinstance(message, HumanMessage):
            latest_user_message = str(message.content).strip()
            break

    # ----------------------------------------------
    # 1. CONTINUE EXISTING BOOKING
    # ----------------------------------------------

    state = _get_booking_state(history)

    if state:

        if str(state.get("stage", "")).startswith(MANAGE_STAGES):
            return _handle_manage_state(state, latest_user_message)

        return _handle_booking_state(
            history,
            state,
            latest_user_message
        )

    # ----------------------------------------------
    # 1b. HISTORY / CANCEL / RESCHEDULE
    # ----------------------------------------------

    intent = _detect_manage_intent(latest_user_message)

    if intent:
        return _start_manage_flow(intent, latest_user_message)

    # A lone phone number with no flow running: do not let the LLM
    # invent a reply (it has no access to the appointment records).
    if re.fullmatch(r"\d{10}", latest_user_message.strip()):
        return (
            "I'm not sure what you'd like to do with that number. "
            "Say **my appointments**, **cancel appointment** or "
            "**reschedule appointment**."
        )

    # ----------------------------------------------
    # 2. DETECT SLOT SELECTION
    # ----------------------------------------------

    previous_slots = _get_previous_slot_list(history)

    if previous_slots:

        selected_slot = _select_slot(
            latest_user_message,
            previous_slots
        )

        if selected_slot:

            slot = _get_slot_details(
                selected_slot["slot_id"]
            )

            if slot is None:
                return "The selected slot does not exist. Please check availability again."

            if slot["is_booked"]:
                return "Sorry, this slot is already booked. Please select another slot."

            state = {
                "stage": "name",
                "slot_id": selected_slot["slot_id"],
                "patient_name": "",
                "phone": "",
            }

            return _save_state(
                f"You selected **{slot['time']}** with "
                f"**{slot['doctor']}** ({slot['specialty']}).\n\n"
                f"Date: {slot['date']}\n\n"
                f"Consultation Fee: Rs. {slot['fee']}\n\n"
                f"Slot ID: {slot['slot_id']}\n\n"
                "**The appointment is NOT booked yet.**\n\n"
                "Please provide the patient's full name.",
                state
            )

    # ----------------------------------------------
    # 3. DEPARTMENT QUESTIONS
    # ----------------------------------------------

    latest_lower = latest_user_message.lower()

    department_question_patterns = [
        r"\bwhat\b.*\bdepartments?\b",
        r"\bwhich\b.*\bdepartments?\b",
        r"\bwhat all departments\b",
        r"\ball departments\b",
        r"\bdepartment list\b",
        r"\bdepartments?\b.*\b(do you have|are available|available|offered|provide)\b",
        r"\b(show|list)\b.*\bdepartments?\b",
        r"\bavailable departments?\b",
    ]

    if any(
        re.search(pattern, latest_lower)
        for pattern in department_question_patterns
    ):

        departments = get_departments()

        if not departments:
            return "Sorry, no departments are currently available."

        department_list = "\n".join(
            f"{index}. {department}"
            for index, department in enumerate(departments, start=1)
        )

        return (
            "Welcome to CityCare Hospital!\n\n"
            "**Our Available Departments:**\n\n"
            f"{department_list}\n\n"
            "Which department would you like to consult?"
        )

    # ----------------------------------------------
    # 4. NORMAL LLM EXECUTION
    # ----------------------------------------------

    cleaned_history = []

    for message in history:

        content = _clean_message(message.content)

        if isinstance(message, HumanMessage):
            cleaned_history.append(
                HumanMessage(content=content)
            )

        elif isinstance(message, AIMessage):
            cleaned_history.append(
                AIMessage(content=content)
            )

        elif isinstance(message, ToolMessage):
            cleaned_history.append(message)

    messages = [
        SystemMessage(content=get_system_prompt() + MANAGE_PROMPT_NOTE)
    ] + cleaned_history

    for _ in range(8):

        response = _llm.invoke(messages)

        messages.append(response)

        if not response.tool_calls:

            text = (response.content or "").strip()

            # Small models sometimes print a tool call as plain JSON text.
            # Never show that to the patient.
            if re.match(r"^[\[{]", text) and re.search(
                r'"(name|function|parameters|arguments)"', text
            ):
                return (
                    "Sorry, I didn't understand that. Please tell me the "
                    "department and date you would like, or ask me a "
                    "question about the hospital."
                )

            return (
                text
                or "I couldn't generate a response. Please try again."
            )

        for call in response.tool_calls:

            tool_name = call["name"]
            args = call.get("args", {})

            tool_obj = TOOL_MAP.get(tool_name)

            if tool_obj is None:

                result = {
                    "success": False,
                    "message": "Unsupported operation.",
                }

            else:

                try:
                    result = tool_obj.invoke(args)

                except Exception as exc:

                    result = {
                        "success": False,
                        "message": f"Operation failed: {exc}",
                    }

            messages.append(
                ToolMessage(
                    content=str(result),
                    tool_call_id=call["id"],
                )
            )

            # --------------------------------------
            # DISPLAY ALL AVAILABLE SLOTS
            # --------------------------------------

            if tool_name == "check_availability":

                if not result:

                    return (
                        "There are no available appointment slots "
                        "for that department on the requested date. "
                        "Please choose another date."
                    )

                lines = []

                for index, slot in enumerate(result, start=1):

                    lines.append(
                        f"{index}. {slot['time']} — "
                        f"{slot['doctor']} "
                        f"({slot['specialty']}), "
                        f"{slot['date']}, "
                        f"Rs. {slot['fee']} "
                        f"| Slot ID: {slot['slot_id']}"
                    )

                return (
                    f"I found {len(result)} available appointment slots.\n\n"
                    "**Complete Available Slots:**\n\n"
                    + "\n".join(lines)
                    + "\n\nPlease tell me which time you prefer. "
                    "For example, type 10 for 10:00 AM."
                )

    return (
        "Sorry, I couldn't complete your request. "
        "Please try again or call 044-1234-5678."
    )


# --------------------------------------------------
# TERMINAL TEST
# --------------------------------------------------

if __name__ == "__main__":

    history = []

    print("CityCare Hospital Assistant")
    print("Type 'quit' to exit.")

    while True:

        user = input("\nYou: ").strip()

        if user.lower() in ("quit", "exit"):
            break

        history.append(
            HumanMessage(content=user)
        )

        reply = chat(history)

        history.append(
            AIMessage(content=reply)
        )

        print("\nBot:", _clean_message(reply))