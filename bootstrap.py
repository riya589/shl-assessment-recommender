"""
bootstrap.py — One-shot setup + server start.
Run: python3 bootstrap.py   (from anywhere)
"""

import subprocess
import sys
import os

# Always work from the directory this script lives in
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)

PYTHON = sys.executable

print("=" * 55)
print("SHL Recommender — Bootstrap")
print(f"Working dir: {SCRIPT_DIR}")
print("=" * 55)

# Step 1: Install dependencies
print("\n[1/3] Installing dependencies...")
subprocess.check_call(
    [PYTHON, "-m", "pip", "install", "-r", "requirements.txt", "-q"],
)
print("      Done.")

# Step 2: Build FAISS index
print("\n[2/3] Building vector store (catalog.faiss)...")
subprocess.check_call([PYTHON, "embedder.py"])
print("      Done.")

# Step 3: Start server
print("\n[3/3] Starting server at http://127.0.0.1:8000 ...")
print("      Swagger UI: http://127.0.0.1:8000/docs")
print("      Press Ctrl+C to stop.\n")
os.execv(PYTHON, [PYTHON, "-m", "uvicorn", "main:app",
                  "--host", "0.0.0.0", "--port", "8000", "--reload"])
