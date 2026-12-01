"""
Run script for Fraud Detection Mini Project.
Starts the unified FastAPI server (backend + frontend) and opens the dashboard in the default browser.
"""

import os
import sys
import time
import webbrowser
from pathlib import Path
import uvicorn

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def check_files():
    model_path = ROOT / "artifacts" / "fraud_model.joblib"
    metrics_path = ROOT / "artifacts" / "metrics.json"
    frontend_dir = ROOT / "frontend"
    index_file = frontend_dir / "index.html"

    print("=" * 60)
    print("  Fraud Detection System - System Check")
    print("=" * 60)

    if not model_path.exists():
        print(f"[!] Warning: Trained model not found at {model_path}")
        print("    If you have train_model.py, run: python train_model.py")
    else:
        print(f"[OK] Model found: {model_path.name}")

    if not metrics_path.exists():
        print(f"[!] Warning: Metrics not found at {metrics_path}")
    else:
        print(f"[OK] Metrics found: {metrics_path.name}")

    if not (frontend_dir.exists() and index_file.exists()):
        print(f"[!] Error: Frontend directory or index.html missing at {frontend_dir}")
        sys.exit(1)
    else:
        print(f"[OK] Frontend found: {index_file.name}")

def main():
    check_files()

    port = int(os.environ.get("PORT", 8000))
    is_deployed = bool(os.environ.get("RENDER") or os.environ.get("PORT"))
    host = "0.0.0.0" if is_deployed else "127.0.0.1"

    print("-" * 60)
    print(f"Starting server on http://{host}:{port} ...")
    if not is_deployed:
        print("Open http://127.0.0.1:8000 in your browser to view the application.")
        print("Press CTRL+C in this terminal to stop the server.")

        # Open browser automatically only during local development
        def open_browser():
            time.sleep(1.2)
            webbrowser.open(f"http://127.0.0.1:{port}")

        import threading
        threading.Thread(target=open_browser, daemon=True).start()
    print("=" * 60)

    # Start the FastAPI server (serving both API and frontend UI)
    uvicorn.run("backend.app:app", host=host, port=port, reload=False)

if __name__ == "__main__":
    main()
