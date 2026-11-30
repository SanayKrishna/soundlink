import sys
from pathlib import Path

# Let tests import the flat project modules (config, framing, encoder, ...).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
