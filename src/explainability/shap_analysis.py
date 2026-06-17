"""SHAP explainability analysis for the match prediction model."""
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import os

from src.data.dataset_builder import generate_historical_dataset
from src.features.team_features import TEAM_FEATURES


FEAT_LABELS = {
    "home_elo":              "Home Elo Rating",
    "away_elo":              "Away Elo Rating",
    "elo_diff":              "Elo Difference",
    "home_rank":             "Home FIFA Rank",
    "away_rank":             "Away FIFA Rank",
    "rank_diff":             "Rank Difference",
    "neutral":               "Neutral Venue",
    "home_xg":               "Home xG / 90",
    "away_xg":               "Away xG / 90",
    "home_poss":             "Home Possession %",
    "home_star_power":       "Home Star Power",
    "away_star_power":       "Away Star Power",
    "home_offensive_str":    "Home Offensive Strength",
    "away_offensive_str":    "Away Offensive Strength",
    "home_defensive_str":    "Home Defensive Strength",
    "away_defensive_str":    "Away Defensive Strength",
    "home_historical_score": "Home WC History",
    "away_historical_score": "Away WC History",
    "home_pressure_score":   "Home Pressure Score",
    "away_pressure_score":   "Away Pressure Score",
    "home_chem_score":       "Home Chemistry",
    "away_chem_score":       "Away Chemistry",
    "home_coach_score":      "Home Coach Score",
    "away_coach_score":      "Away Coach Score",
    "home_pen_shootout_pct": "Home Penalty %",
    "away_pen_shootout_pct": "Away Penalty %",
}


def run_shap_analysis(trained: dict, n_background: int = 500,
                      output_dir: str = "reports/shap") -> pd.DataFrame:
    """Compute SHAP values for XGBoost model, save plots, return summary."""
    os.makedirs(output_dir, exist_ok=True)
    df = generate_historical_dataset(2000, seed=99)
    # enrich
    for prefix, col in [("home", "home_team"), ("away", "away_team")]:
        for feat in ["offensive_str", "defensive_str", "historical_score",
                     "pressure_score", "chem_score", "coach_score", "pen_shootout_pct"]:
            df[f"{prefix}_{feat}"] = df[col].map(
                lambda t, f=feat: TEAM_FEATURES.loc[t, f] if t in TEAM_FEATURES.index else 0
            )

    X = df[trained["feature_cols"]].fillna(0)
    model = trained["models"]["xgboost"]

    explainer = shap.TreeExplainer(model)
    shap_output = explainer.shap_values(X.values[:n_background])

    # Handle multi-class: use class 0 (home win) SHAP values
    if isinstance(shap_output, list):
        shap_arr = np.array(shap_output[0])   # shape (n_samples, n_features)
    elif hasattr(shap_output, "ndim") and shap_output.ndim == 3:
        shap_arr = shap_output[:, :, 0]        # (n_samples, n_features, n_classes) -> class 0
    else:
        shap_arr = np.array(shap_output)

    if shap_arr.ndim != 2:
        shap_arr = shap_arr.reshape(n_background, -1)

    feat_names = [FEAT_LABELS.get(c, c) for c in trained["feature_cols"]]

    # Summary plot
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_arr, X.iloc[:n_background],
                      feature_names=feat_names, show=False)
    plt.title("SHAP Feature Importance - Home Win Probability",
              fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    mean_abs = np.abs(shap_arr).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature": feat_names,
        "mean_abs_shap": mean_abs,
    }).sort_values("mean_abs_shap", ascending=False)

    importance_df.to_csv(f"{output_dir}/feature_importance.csv", index=False)
    print(f"SHAP analysis complete -> {output_dir}/")
    return importance_df


if __name__ == "__main__":
    import joblib
    trained = joblib.load("models/match_predictor.pkl")
    df = run_shap_analysis(trained)
    print(df.head(10).to_string(index=False))
