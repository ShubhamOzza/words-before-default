#!/bin/bash
# Start the API (internal only), warm the models in the background, then serve the reviewer console.
set -e
uvicorn app.api:app --host 127.0.0.1 --port 8000 --log-level warning &
python - <<'EOF' &
import time, httpx
for _ in range(180):
    try:
        httpx.get("http://127.0.0.1:8000/health", timeout=2)
        break
    except Exception:
        time.sleep(1)
httpx.post("http://127.0.0.1:8000/triage", json={"text": "warm-up message"}, timeout=600)
print("models warm", flush=True)
EOF
exec streamlit run app/ui.py --server.port 7860 --server.address 0.0.0.0 --server.headless true \
     --browser.gatherUsageStats false --client.toolbarMode viewer
