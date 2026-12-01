"""Central paths and constants for the Words Before Default project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
SYNTHETIC = DATA / "synthetic"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"

SEED = 42

# Hardship taxonomy used by the extractor (component a): see wbd.features.hardship_schema.

# Reg F (12 CFR 1006.14) call-frequency presumption: more than 7 call attempts
# in 7 days, or a call within 7 days after a phone conversation, about one debt.
REG_F_MAX_CALLS_7D = 7
REG_F_COOLDOWN_DAYS_AFTER_CONVERSATION = 7
