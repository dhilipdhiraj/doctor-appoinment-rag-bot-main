import os
import requests
from dotenv import load_dotenv

load_dotenv(".env")

KEY = os.environ["NVIDIA_API_KEY"]
HEADERS = {"Authorization": f"Bearer {KEY}"}
BASE = "https://integrate.api.nvidia.com/v1"

models = requests.get(f"{BASE}/models", headers=HEADERS, timeout=30).json()["data"]
candidates = sorted(m["id"] for m in models if "embed" in m["id"].lower())

print("Embedding models listed:", len(candidates))

for model_id in candidates:
    resp = requests.post(
        f"{BASE}/embeddings",
        headers=HEADERS,
        json={
            "model": model_id,
            "input": ["hello"],
            "input_type": "passage",
            "encoding_format": "float",
        },
        timeout=60,
    )
    status = "WORKS" if resp.status_code == 200 else f"fails ({resp.status_code})"
    print(f"{status:14} {model_id}")