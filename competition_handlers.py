def run_ml_competition_info(args: argparse.Namespace) -> int:
    """Show the competition framework information."""
    print("ATLAS ML COMPETITION INFO")
    print("=" * 60)
    print("Frameworks: strategy, xgboost, lightgbm, pytorch,")
    print("            pytorch_mlp, pytorch_lstm, pytorch_gru,")
    print("            pytorch_temporal_cnn, pytorch_transformer,")
    print("            quant")
    print("Domains: classification, regression")
    print("Persistence: JSON artifacts with SHA-256 checksums")
    print("Safety: competition results never auto-promote or bypass RiskGate")
    return 0


def run_ml_competition_run(args: argparse.Namespace) -> int:
    """Run a competition (placeholder - requires model artifacts)."""
    print("ATLAS ML COMPETITION RUN")
    print("=" * 60)
    print("Competition run requires trained model artifacts.")
    print("Use 'atlas ml pytorch train' to train models first.")
    return 0


def run_ml_competition_evaluate(args: argparse.Namespace) -> int:
    """Evaluate a competition result."""
    print("ATLAS ML COMPETITION EVALUATE")
    print("=" * 60)
    print("Use 'atlas ml competition results' to view results.")
    return 0


def run_ml_competition_results(args: argparse.Namespace) -> int:
    """Show competition results."""
    print("ATLAS ML COMPETITION RESULTS")
    print("=" * 60)
    print("No competition results stored yet.")
    print("Run 'atlas ml competition run' to start a competition.")
    return 0


def run_ml_competition_inspect(args: argparse.Namespace) -> int:
    """Inspect a competition result."""
    print("ATLAS ML COMPETITION INSPECT")
    print("=" * 60)
    print("No competition results stored yet.")
    return 0


def run_ml_competition_compare(args: argparse.Namespace) -> int:
    """Compare competition results."""
    print("ATLAS ML COMPETITION COMPARE")
    print("=" * 60)
    print("No competition results stored yet.")
    return 0
