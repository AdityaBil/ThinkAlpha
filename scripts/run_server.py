"""Start the Alpha Pipeline FastAPI server.

    python scripts/run_server.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Ensure root directory is on sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uvicorn

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the ThinkAlpha API server.")
    parser.add_argument("--host", default=os.environ.get("ALPHA_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    args = parser.parse_args()

    print(f"Starting Alpha Pipeline API on http://{args.host}:{args.port} ...")
    uvicorn.run("alpha.api.main:app", host=args.host, port=args.port, reload=args.reload)
