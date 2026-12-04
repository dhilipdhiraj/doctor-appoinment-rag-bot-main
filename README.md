# CityCare Appointment Assistant

A Streamlit hospital information and appointment assistant using SQLite, LangChain tools, Ollama and Chroma.

## Supported appointment departments

- Cardiology — Dr. Ravi Kumar
- Dermatology — Dr. Meena Iyer
- Orthopedics — Dr. Arjun Reddy
- Neurology — Dr. Suresh Babu

The department list in the SQLite doctors table is authoritative. Other departments cannot be booked. The application removes doctors outside the configured list when it starts.

## Requirements

- Python 3.10+
- Ollama running locally
- Ollama models: `llama3.2:3b` and `nomic-embed-text`

## Setup on Ubuntu

```bash
cd doctor-appoinment-rag-bot-main
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

Make sure Ollama is running:

```bash
ollama serve
```

In a second terminal, from the project directory:

```bash
source venv/bin/activate
python -m src.ingest
streamlit run app.py
```

`python -m src.ingest` rebuilds the Chroma vector store from the cleaned files in `data/`. It is intentionally necessary after changing hospital FAQ, department, doctor or policy documents.

## Appointment behaviour

- Availability is read directly from SQLite. The chatbot lists every open slot returned by the database, with its actual slot ID.
- Booking is only performed after explicit patient confirmation.
- The appointment ID is the SQLite-generated ID returned by the successful insert.
- A slot is reserved atomically to prevent two patients booking the same slot.
- The My Bookings tab uses the phone number supplied at booking.
- Cancellation and rescheduling verify the appointment ID and registered phone number.

## Notes

- The included SQLite database is retained to preserve existing appointment records.
- The old vector store is not included because it may contain stale department information. Rebuild it with `python -m src.ingest`.
- Do not upload the `venv/`, `.env`, patient database or API keys to a public repository.
