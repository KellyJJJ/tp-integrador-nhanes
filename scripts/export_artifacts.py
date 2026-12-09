"""Genera app/artifacts/ a partir de data/nhanes_limpio.csv.  Uso: python scripts/export_artifacts.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tpi.artifacts import export_all

if __name__ == "__main__":
    export_all()
