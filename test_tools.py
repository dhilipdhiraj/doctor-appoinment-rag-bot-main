"""Manual smoke test for the SQLite appointment tools.

Run from the project directory with:
    python test_tools.py
"""
from datetime import date, timedelta
from src.db import init_db, seed_data
from src.tools import (
    check_availability, book_appointment,
    cancel_appointment, reschedule_appointment,
)

init_db()
seed_data()

target_day = date.today()
slots = []
for offset in range(8):
    candidate = target_day + timedelta(days=offset)
    if candidate.weekday() == 6:
        continue
    slots = check_availability("Cardiology", candidate.isoformat())
    if len(slots) >= 2:
        target_day = candidate
        break

if len(slots) < 2:
    raise SystemExit("Not enough available Cardiology slots to run the smoke test.")

phone = "9999999999"
print("1. Availability:", len(slots), "slots")
booking = book_appointment("Test Patient", phone, slots[0]["slot_id"])
print("2. Booking:", booking)
if not booking["success"]:
    raise SystemExit("Booking smoke test failed.")

double_booking = book_appointment("Another Patient", "8888888888", slots[0]["slot_id"])
print("3. Double booking (expected failure):", double_booking)
if double_booking["success"]:
    raise SystemExit("Double booking protection failed.")

wrong_phone = cancel_appointment(booking["appointment_id"], "0000000000")
print("4. Wrong phone cancellation (expected failure):", wrong_phone)
if wrong_phone["success"]:
    raise SystemExit("Phone verification failed.")

rescheduled = reschedule_appointment(
    booking["appointment_id"], phone, slots[1]["slot_id"]
)
print("5. Reschedule:", rescheduled)
if not rescheduled["success"]:
    raise SystemExit("Reschedule smoke test failed.")

cancelled = cancel_appointment(rescheduled["appointment_id"], phone)
print("6. Cancel new booking:", cancelled)
if not cancelled["success"]:
    raise SystemExit("Cancellation smoke test failed.")

print("All appointment-tool smoke tests passed.")
