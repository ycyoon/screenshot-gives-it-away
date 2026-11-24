from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OPERA = RAW / "opera"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
OPERA_REVISION = "6f26a2c5cc69084f1714e39db9776e61791344d6"
