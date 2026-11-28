from pathlib import Path
import subprocess
import sys
import re
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = PROJECT_ROOT / "grid_search_v3_results.csv"


# ============================================================
# GRID CONFIGURATION
# ============================================================

CONFIGS = [
    (4, 50),
    (6, 50),
    (8, 50),
]


# ============================================================
# RUN ONE CONFIGURATION
# ============================================================

def run_configuration(window_size, overlap):

    print("\n")
    print("=" * 70)
    print(
        f"GRID SEARCH: WINDOW={window_size}s | "
        f"OVERLAP={overlap}%"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # Expected split directory
    # --------------------------------------------------------

    split_dir = (
        PROJECT_ROOT
        / "dataset"
        / "splits_grid"
        / f"w{window_size}_o{overlap}"
    )

    if not split_dir.exists():

        print(
            f"ERROR: Split directory not found:\n"
            f"{split_dir}"
        )

        return None

    # --------------------------------------------------------
    # Run V3 training
    #
    # train_v3.py must accept:
    #
    # python train_v3.py <window> <overlap>
    # --------------------------------------------------------

    command = [
        sys.executable,
        "-u",
        str(PROJECT_ROOT / "src" / "train_v3.py"),
        str(window_size),
        str(overlap),
    ]

    print("\nRunning:")
    print(" ".join(command))
    print()

    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True
    )

    print(result.stdout)

    if result.returncode != 0:

        print("\nTRAINING FAILED")
        print(result.stderr)

        return None

    # --------------------------------------------------------
    # Extract best validation metric
    # --------------------------------------------------------

    pattern = (
        r"Best validation Specificity "
        r"@ 95% Sensitivity:\s*([0-9.]+)"
    )

    match = re.search(
        pattern,
        result.stdout
    )

    if match:

        specificity = float(
            match.group(1)
        )

    else:

        print(
            "WARNING: Could not find "
            "validation specificity."
        )

        specificity = None

    # --------------------------------------------------------
    # Extract best epoch
    # --------------------------------------------------------

    epoch_pattern = (
        r"Best epoch:\s*(\d+)"
    )

    epoch_match = re.search(
        epoch_pattern,
        result.stdout
    )

    best_epoch = (
        int(epoch_match.group(1))
        if epoch_match
        else None
    )

    return {
        "window_size": window_size,
        "overlap": overlap,
        "validation_specificity_95_sensitivity":
            specificity,
        "best_epoch": best_epoch,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("R3D-18 V3 GRID SEARCH")
    print("=" * 70)

    print("\nConfigurations:")

    for window, overlap in CONFIGS:

        print(
            f"  Window = {window}s | "
            f"Overlap = {overlap}%"
        )

    print(
        "\nMain metric: "
        "Specificity @ 95% Sensitivity"
    )

    results = []

    # --------------------------------------------------------
    # Run all configurations
    # --------------------------------------------------------

    for window_size, overlap in CONFIGS:

        result = run_configuration(
            window_size,
            overlap
        )

        if result is not None:

            results.append(
                result
            )

    # --------------------------------------------------------
    # No results
    # --------------------------------------------------------

    if not results:

        print(
            "\nNo successful configurations."
        )

        return

    # --------------------------------------------------------
    # Create results dataframe
    # --------------------------------------------------------

    results_df = pd.DataFrame(
        results
    )

    # Sort by main metric
    results_df = results_df.sort_values(
        by="validation_specificity_95_sensitivity",
        ascending=False
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    results_df.to_csv(
        RESULTS_FILE,
        index=False
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\n")
    print("=" * 70)
    print("GRID SEARCH RESULTS")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Best configuration
    # --------------------------------------------------------

    best = results_df.iloc[0]

    print("\n")
    print("=" * 70)
    print("BEST CONFIGURATION")
    print("=" * 70)

    print(
        f"Window size : "
        f"{int(best['window_size'])}s"
    )

    print(
        f"Overlap     : "
        f"{int(best['overlap'])}%"
    )

    print(
        f"Validation Specificity @ 95% Sensitivity : "
        f"{best['validation_specificity_95_sensitivity']:.4f}"
    )

    print(
        f"Best epoch  : "
        f"{int(best['best_epoch'])}"
    )

    print(
        f"\nResults saved to:\n"
        f"{RESULTS_FILE}"
    )


if __name__ == "__main__":
    main()