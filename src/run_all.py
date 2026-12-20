import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from src.eda_and_ablation import run_eda_and_ablation
from src.train_evaluate import run_training_and_evaluation


def main():
    parser = argparse.ArgumentParser(description="Run the full credit default prediction pipeline.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/default_credit_card_clients.csv"),
        help="Path to the UCI CSV file",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("figures"),
        help="Folder to save plots",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=Path("outputs"),
        help="Folder to save JSON results",
    )
    args = parser.parse_args()

    print("Step 1/2: EDA, clustering, and preprocessing ablation")
    eda_res = run_eda_and_ablation(
        csv_path=args.data,
        figures_dir=args.figures_dir,
        outputs_dir=args.outputs_dir,
    )
    print(f"Loaded {eda_res['audit']['raw_rows']} rows -> {eda_res['audit']['rows_after_dedup']} unique rows.")

    print("\nStep 2/2: Nested 5x3 CV, cost analysis, and SHAP")
    model_res = run_training_and_evaluation(
        csv_path=args.data,
        figures_dir=args.figures_dir,
        outputs_dir=args.outputs_dir,
    )
    print(f"Done. Best model: {model_res['winner_model']}")
    print(f"Saved JSON outputs to: {args.outputs_dir}")
    print(f"Saved plots to: {args.figures_dir}")


if __name__ == "__main__":
    main()
