import streamlit as st
from datetime import date, timedelta
from langchain_core.messages import HumanMessage, AIMessage

from src.agent import chat as agent_chat, _clean_message
from src.qa import handle_direct
from src.pdf_check import (                                # NEW
    check_pdf,
    stream_summary,
    stream_answer,
    is_report_question,
    REPLIES,
)
from src.db import get_conn, init_db, seed_data, get_departments
from src.tools import (
    check_availability,
    book_appointment,
    cancel_appointment,
    reschedule_appointment,
)

st.set_page_config(
    page_title="CityCare Appointments",
    page_icon="🏥",
    layout="wide"
)

init_db()
seed_data()

FALLBACK_REPLY = (
    "Sorry, I couldn't process that. Please try again "
    "or call the hospital at 044-1234-5678."
)


def phone_input(label, key):
    return st.text_input(
        label,
        key=key,
        max_chars=10,
        placeholder="Enter 10-digit mobile number"
    )


def safe_text(reply):
    """Clean the reply and never return an empty string."""
    try:
        cleaned = _clean_message(reply) if reply else ""
    except Exception:
        cleaned = str(reply or "")
    return cleaned if cleaned and cleaned.strip() else FALLBACK_REPLY


st.title("🏥 CityCare Appointment Assistant")

tab_chat, tab_book, tab_cancel, tab_resched, tab_my_bookings = st.tabs(
    [
        "Ask a question",
        "Book appointment",
        "Cancel appointment",
        "Reschedule",
        "My Bookings"
    ]
)

# =====================================================
# TAB 1: CHATBOT
# =====================================================

with tab_chat:

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(safe_text(message["content"]))


    # NEW: shows which report is active, with a button to remove it
    active_report = st.session_state.get("report")

    if active_report:
        info_col, remove_col = st.columns([5, 1])
        info_col.caption(
            f"📄 Active report: **{active_report['name']}** "
            "- ask me about any value in it."
        )
        if remove_col.button("Remove report"):
            st.session_state.pop("report", None)
            st.rerun()

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.session_state.pop("report", None)       # NEW
        st.rerun()

    # ---------------- chat input with a "+" attach button ----------------

    submission = st.chat_input(
        "Ask about doctors, departments, timings, fees, insurance...",
        accept_file=True,
        file_type=["pdf"],
    )

    question = None
    pdf_file = None

    if submission:
        question = (submission.text or "").strip()
        pdf_file = submission.files[0] if submission.files else None

    # ---------------- NEW: PDF attached ----------------
    # Medical PDF: remember it, then either answer the typed question
    # from it, or (no question) stream a short explanation.

    if pdf_file is not None:

        status, pdf_text = check_pdf(pdf_file)      # fast, no LLM

        user_line = f"📄 Uploaded: {pdf_file.name}"
        if question:
            user_line += f"\n\n{question}"

        st.session_state.messages.append({
            "role": "user",
            "content": user_line
        })

        with st.chat_message("user"):
            st.write(user_line)

        with st.chat_message("assistant"):

            if status == "ok":

                # keep the report for follow-up questions
                st.session_state["report"] = {
                    "name": pdf_file.name,
                    "text": pdf_text,
                }

                try:
                    if question:
                        pdf_reply = st.write_stream(
                            stream_answer(pdf_text, question)
                        )
                    else:
                        pdf_reply = st.write_stream(stream_summary(pdf_text))
                except Exception as error:
                    pdf_reply = f"Sorry, I couldn't read that PDF ({error})."
                    st.markdown(pdf_reply)

            else:
                st.session_state.pop("report", None)
                pdf_reply = REPLIES[status]
                st.markdown(pdf_reply)

        st.session_state.messages.append({
            "role": "assistant",
            "content": pdf_reply,
            "sources": ["Uploaded PDF"]
        })

    # ---------------- normal text question ----------------

    if question and pdf_file is None:

        previous_history = st.session_state.messages.copy()

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        # Is a booking conversation in progress? (the agent hides
        # its state inside its last reply)
        last_reply = ""
        if previous_history and previous_history[-1].get("role") == "assistant":
            last_reply = str(previous_history[-1].get("content", ""))

        in_booking = "BOOKING_STATE" in last_reply

        report = st.session_state.get("report")

        # NEW: a report is loaded and the question is about it
        if report and not in_booking and is_report_question(
            question, report["text"]
        ):

            with st.chat_message("assistant"):
                try:
                    answer = st.write_stream(
                        stream_answer(report["text"], question)
                    )
                except Exception as error:
                    answer = f"Sorry, I couldn't read the report ({error})."
                    st.markdown(answer)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": [f"Uploaded report: {report['name']}"]
            })

        # everything else: your original flow, unchanged
        else:

            with st.chat_message("assistant"):

                with st.spinner("Thinking..."):

                    # 1) Database answers: unavailable departments / doctors,
                    #    department and doctor lists, callback phone numbers
                    direct = None

                    if not in_booking:
                        direct = handle_direct(
                            question,
                            previous_history,
                            handle_registered=False
                        )

                    if direct:

                        raw_reply, sources = direct

                    # 2) Everything else -> tool-enabled agent
                    #    (live availability and bookings from SQLite)
                    else:

                        agent_history = []

                        for item in previous_history:
                            if item.get("role") == "user":
                                agent_history.append(
                                    HumanMessage(content=item["content"])
                                )
                            elif item.get("role") == "assistant":
                                agent_history.append(
                                    AIMessage(content=item["content"])
                                )

                        agent_history.append(HumanMessage(content=question))

                        try:
                            raw_reply = agent_chat(agent_history)
                        except Exception as error:
                            raw_reply = FALLBACK_REPLY
                            st.warning(f"Assistant error: {error}")

                        sources = ["Live hospital database / appointment tools"]

                # IMPORTANT: keep the RAW reply (it carries the hidden booking
                # state); only the displayed text is cleaned.
                if not raw_reply or not str(raw_reply).strip():
                    raw_reply = FALLBACK_REPLY

                st.markdown(safe_text(raw_reply))


            # save ONCE, raw
            st.session_state.messages.append({
                "role": "assistant",
                "content": raw_reply,
                "sources": sources
            })


# =====================================================
# TAB 2: BOOK APPOINTMENT
# =====================================================

with tab_book:

    specialties = get_departments()

    if not specialties:

        st.warning("No departments are configured yet.")

    else:

        specialty = st.selectbox(
            "Department / Specialty",
            specialties
        )

        day = st.date_input(
            "Date",
            min_value=date.today(),
            max_value=date.today() + timedelta(days=7),
            key="booking_day"
        )

        slots = check_availability(
            specialty,
            day.isoformat()
        )

        if not slots:

            st.info(
                "No open appointment slots for this department "
                "on that date. Please try another day."
            )

        else:

            slot = st.selectbox(
                "Available slots",
                slots,
                format_func=lambda s:
                    f"{s['time']} | {s['doctor']} | Rs. {s['fee']}"
            )

            name = st.text_input(
                "Patient name",
                key="booking_name"
            )

            phone = phone_input(
                "Phone number (10 digits)",
                "booking_phone"
            )

            if st.button("Confirm booking", type="primary"):

                if len(name.strip()) < 2:

                    st.error("Please enter the patient name.")

                elif not (phone.isdigit() and len(phone) == 10):

                    st.error("Please enter a valid 10-digit phone number.")

                else:

                    result = book_appointment(
                        name.strip(),
                        phone,
                        slot["slot_id"]
                    )

                    if result["success"]:

                        st.success(
                            f"Appointment confirmed! Appointment ID: {result['appointment_id']}"
                        )
                        st.write(
                            f"**Doctor:** {result['doctor']}  \n"
                            f"**Department:** {result.get('department', specialty)}  \n"
                            f"**Date:** {result['date']}  \n"
                            f"**Time:** {result['time']}  \n"
                            f"**Fee:** Rs. {result.get('fee', slot['fee'])}"
                        )

                        st.caption(
                            "Use the same mobile number in My Bookings "
                            "to view your booking history."
                        )

                    else:

                        st.error(result["message"])


# =====================================================
# TAB 3: CANCEL APPOINTMENT
# =====================================================

with tab_cancel:

    appt_id = st.number_input(
        "Appointment ID",
        min_value=1,
        step=1,
        key="cancel_appt_id"
    )

    cancel_phone = phone_input(
        "Phone number used for booking",
        "cancel_phone"
    )

    if st.button("Cancel appointment"):

        if not (cancel_phone.isdigit() and len(cancel_phone) == 10):

            st.error("Please enter a valid 10-digit phone number.")

        else:

            result = cancel_appointment(
                int(appt_id),
                cancel_phone
            )

            if result["success"]:
                st.success(result["message"])
            else:
                st.error(result["message"])


# =====================================================
# TAB 4: RESCHEDULE APPOINTMENT
# =====================================================

with tab_resched:

    r_id = st.number_input(
        "Appointment ID",
        min_value=1,
        step=1,
        key="r_id"
    )

    r_phone = phone_input(
        "Phone number used for booking",
        "r_phone"
    )

    if r_phone.isdigit() and len(r_phone) == 10 and r_id > 0:
        conn = get_conn()
        current = conn.execute(
            """
            SELECT d.name AS doctor, d.specialty
            FROM appointments a
            JOIN slots s ON s.id = a.slot_id
            JOIN doctors d ON d.id = s.doctor_id
            WHERE a.id = ? AND a.phone = ? AND a.status = 'confirmed'
            """,
            (int(r_id), r_phone)
        ).fetchone()
        conn.close()

        if current is None:
            st.info("Enter a valid active appointment ID and the mobile number used for booking.")
        else:
            st.caption(
                f"Rescheduling is available with the same doctor: "
                f"{current['doctor']} ({current['specialty']})."
            )
            r_day = st.date_input(
                "New date",
                min_value=date.today(),
                max_value=date.today() + timedelta(days=7),
                key="r_day"
            )
            all_slots = check_availability(
                current["specialty"],
                r_day.isoformat()
            )
            r_slots = [
                slot for slot in all_slots
                if slot["doctor"] == current["doctor"]
            ]

            if not r_slots:
                st.info("No open slots with this doctor on that date.")
            else:
                r_slot = st.selectbox(
                    "New slot",
                    r_slots,
                    key="r_slot",
                    format_func=lambda slot:
                        f"{slot['time']} | {slot['doctor']}"
                )

                if st.button("Reschedule appointment"):
                    result = reschedule_appointment(
                        int(r_id),
                        r_phone,
                        r_slot["slot_id"]
                    )
                    if result["success"]:
                        st.success(
                            f"Rescheduled. New Appointment ID: "
                            f"{result['appointment_id']} | "
                            f"{result['doctor']} | "
                            f"{result['date']} at {result['time']}"
                        )
                    else:
                        st.error(result["message"])
    else:
        st.info("Enter your active appointment ID and the 10-digit phone number used for booking.")


# =====================================================
# TAB 5: MY BOOKINGS
# =====================================================

with tab_my_bookings:

    st.subheader("My Appointment History")

    st.write(
        "Enter your registered mobile number to view "
        "your appointment history."
    )

    history_phone = phone_input(
        "Registered mobile number",
        "history_phone"
    )

    if st.button("View My Bookings", type="primary"):

        if not (
            history_phone.isdigit()
            and len(history_phone) == 10
        ):

            st.error("Please enter a valid 10-digit mobile number.")

        else:

            conn = get_conn()

            rows = conn.execute(
                """
                SELECT
                    a.id AS "Appointment ID",
                    a.patient_name AS "Patient Name",
                    d.name AS "Doctor",
                    d.specialty AS "Department",
                    s.date AS "Date",
                    s.time AS "Time",
                    CASE
                        WHEN LOWER(a.status) = 'cancelled' THEN 'Cancelled'
                        WHEN LOWER(a.status) = 'rescheduled' THEN 'Rescheduled'
                        ELSE 'Confirmed'
                    END AS "Status"

                FROM appointments a

                JOIN slots s
                    ON s.id = a.slot_id

                JOIN doctors d
                    ON d.id = s.doctor_id

                WHERE a.phone = ?

                ORDER BY a.id DESC
                """,
                (history_phone,)
            ).fetchall()

            conn.close()

            if rows:

                st.success(
                    f"Found {len(rows)} appointment(s)."
                )

                st.dataframe(
                    [dict(row) for row in rows],
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "Confirmed = Active appointment. "
                    "Rescheduled = Previous appointment entry. "
                    "Cancelled = Cancelled appointment."
                )

            else:

                st.info(
                    "No bookings found for this mobile number."
                )