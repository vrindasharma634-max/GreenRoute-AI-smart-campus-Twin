"""CLI script to initialize and seed the GreenRoute AI SQLite database."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.database.db import init_and_seed_db


def main():
    stats = init_and_seed_db(force_reseed=True)
    print("SQLite database initialized & seeded:", stats)


if __name__ == "__main__":
    main()
