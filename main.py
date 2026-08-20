"""Entry point for the project: `python main.py` launches the Streamlit app."""
import subprocess
import sys
from pathlib import Path


def main():
    app_path = Path(__file__).resolve().parent / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)], check=True)


if __name__ == "__main__":
    main()
