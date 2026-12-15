"""CLI helper script to generate datasets (if missing) and train all GreenRoute AI models."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.generate_dataset import main as generate_main
from ml.training.train_all import DATA_DIR, train_all_models


def main():
    if not (DATA_DIR / "campus_traffic.csv").exists():
        generate_main()
    report = train_all_models()
    print("All models trained and persisted successfully.")
    for name, info in report["models"].items():
        print(f" - {name} ({info['algorithm']}): {info['metrics']}")


if __name__ == "__main__":
    main()
