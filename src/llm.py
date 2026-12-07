import os

from langchain_openai import ChatOpenAI

from src.env import load_env

load_env()


def get_llm():
    api_key = os.getenv("NVIDIA_API_KEY")

    if not api_key:
        raise RuntimeError("NVIDIA_API_KEY is not set.")

    return ChatOpenAI(
        model=os.getenv("NVIDIA_CHAT_MODEL", "nvidia/nemotron-3.5-bolt-e4b"),
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=api_key,
        temperature=0.2,
        max_tokens=1024,
        # thinking OFF = much faster answers for a booking bot
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )