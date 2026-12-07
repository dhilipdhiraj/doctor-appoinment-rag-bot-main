import os
from dotenv import load_dotenv

SECRET_NAMES = ("NVIDIA_API_KEY", "NVIDIA_EMBED_MODEL", "NVIDIA_CHAT_MODEL")


def load_env():
    # local: reads your .env file
    load_dotenv()

    # server: copy Streamlit secrets into environment variables
    try:
        import streamlit as st
        for name in SECRET_NAMES:
            if not os.getenv(name) and name in st.secrets:
                os.environ[name] = str(st.secrets[name])
    except Exception:
        pass