"""
Setup Virtual Environment (venv) for Heart Disease EDA Project
=============================================================
This script automatically:
  1. Creates a Python virtual environment (.venv)
  2. Upgrades pip
  3. Installs all required packages from requirements.txt
  4. Registers the virtual environment kernel with Jupyter Notebook
"""

import sys
import os
import subprocess

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
VENV_DIR = os.path.join(PROJECT_DIR, ".venv")

def main():
    print("=" * 60)
    print("Setting up virtual environment (.venv)...")
    
    # 1. Create venv if it doesn't exist
    if not os.path.exists(VENV_DIR):
        print(f"Creating venv at: {VENV_DIR}")
        subprocess.run([sys.executable, "-m", "venv", VENV_DIR], check=True)
    else:
        print(f"Virtual environment already exists at: {VENV_DIR}")

    # Determine python & pip paths inside venv
    if sys.platform == "win32":
        venv_python = os.path.join(VENV_DIR, "Scripts", "python.exe")
    else:
        venv_python = os.path.join(VENV_DIR, "bin", "python")

    # 2. Upgrade pip
    print("\nUpgrading pip...")
    subprocess.run([venv_python, "-m", "pip", "install", "--upgrade", "pip"], check=True)

    # 3. Install requirements
    req_path = os.path.join(PROJECT_DIR, "requirements.txt")
    if os.path.exists(req_path):
        print(f"\nInstalling packages from {req_path}...")
        subprocess.run([venv_python, "-m", "pip", "install", "-r", req_path], check=True)
    else:
        print("requirements.txt not found!")

    # 4. Register Jupyter kernel
    print("\nRegistering Jupyter notebook kernel...")
    try:
        subprocess.run([
            venv_python, "-m", "ipykernel", "install",
            "--user", "--name", "heart-disease-eda",
            "--display-name", "Python (heart-disease-eda venv)"
        ], check=True)
        print("Jupyter kernel 'heart-disease-eda' registered successfully!")
    except Exception as e:
        print(f"Warning: Could not register ipykernel: {e}")

    print("\n" + "=" * 60)
    print("SUCCESS: Virtual environment set up completely!")
    print("\nTo activate and run:")
    if sys.platform == "win32":
        print("  Cmd:        .venv\\Scripts\\activate.bat")
        print("  PowerShell: .venv\\Scripts\\Activate.ps1")
    else:
        print("  Bash/Zsh:   source .venv/bin/activate")
    print("\nTo execute EDA pipeline with venv Python directly:")
    print(f"  {venv_python} eda_pipeline.py")
    print("=" * 60)

if __name__ == "__main__":
    main()
