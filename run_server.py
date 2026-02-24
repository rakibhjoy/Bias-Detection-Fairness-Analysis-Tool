"""
BiasGuard – One-Command Launcher
=================================
Starts the FastAPI backend + opens the frontend dashboard.

Usage:
    python run_server.py
"""

import os
import sys
import time
import webbrowser
import subprocess
import threading

# Ensure we are in the project root
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_ROOT)

HOST = "127.0.0.1"
PORT = 8000
DASHBOARD_URL = f"http://{HOST}:{PORT}/dashboard/index.html"
API_DOCS_URL = f"http://{HOST}:{PORT}/docs"


def open_browser():
    """Open the dashboard in the default browser after a short delay."""
    time.sleep(2.5)
    print(f"\n{'='*60}")
    print(f"  BiasGuard Dashboard : {DASHBOARD_URL}")
    print(f"  API Docs (Swagger)  : {API_DOCS_URL}")
    print(f"  API Health          : http://{HOST}:{PORT}/health")
    print(f"{'='*60}")
    print(f"\n  Press CTRL+C to stop the server.\n")
    webbrowser.open(DASHBOARD_URL)


def main():
    print(r"""
    ____  _           ______                     __
   / __ )(_)___ _____/ ____/_  ______ __________/ /
  / __  / / __ `/ __/ / __/ / / / __ `/ ___/ __  / 
 / /_/ / / /_/ (__  ) /_/ / /_/ / /_/ / /  / /_/ /  
/_____/_/\__,_/____/\____/\__,_/\__,_/_/   \__,_/   
                                                     
    Bias Detection & Fairness Analysis Tool v1.0
    """)

    # Start browser opener in background
    threading.Thread(target=open_browser, daemon=True).start()

    # Start uvicorn
    try:
        import uvicorn
        uvicorn.run(
            "src.api.main:app",
            host=HOST,
            port=PORT,
            reload=False,
            log_level="info",
        )
    except KeyboardInterrupt:
        print("\nServer stopped.")
        sys.exit(0)


if __name__ == "__main__":
    main()
