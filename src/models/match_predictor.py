"""Match prediction model: XGBoost, LightGBM, CatBoost, RF, LR ensemble."""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import joblib, os

from src.data.dataset_builder import generate_historical_dataset
from src.features.team_features import TEAM_FEATURES

FEATURE_COLS = [
    "home_elo", "away_elo", "elo_diff",
    "home_rank", "away_rank", "rank_diff",
    "neutral", "home_xg", "away_xg",
    "home_poss", "home_star_power", "away_star_power",
    "home_offensive_str", "away_offensive_str",
    "home_defensive_str", "away_defensive_str",
    "home_historical_score", "away_historical_score",
    "home_pressure_score", "away_pressure_score",
    "home_chem_score", "away_chem_score",
    "home_coach_score", "away_coach_score",
    "home_pen_shootout_pct", "away_pen_shootout_pct",
]
MODEL_PATH = "models/match_predictor.pkl"


def _enrich(df: pd.DataFrame) -> pd.DataFrame:
    for prefix, col in [("home", "home_team"), ("away", "away_team")]:
        for feat in ["offensive_str", "defensive_str", "historical_score",
                     "pressure_score", "chem_score", "coach_score", "pen_shootout_pct"]:
            df[f"{prefix}_{feat}"] = df[col].map(
                lambda t, f=feat: float(TEAM_FEATURES.loc[t, f]) if t in TEAM_FEATURES.index else 0.0
            )
    return df


def build_and_train(n_matches: int = 8000) -> dict:
    df = _enrich(generate_historical_dataset(n_matches))
    X_df = df[FEATURE_COLS].fillna(0)
    y    = df["result"].values
    X    = X_df.values

    # Scale for LR
    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)

    models = {}

    print("  Training XGBoost...")
    xgb_m = xgb.XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.08,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="mlogloss", random_state=42, verbosity=0,
    )
    xgb_m.fit(X, y)
    print(f"    XGBoost train acc: {accuracy_score(y, xgb_m.predict(X)):.4f}")
    models["xgboost"] = xgb_m

    print("  Training LightGBM...")
    lgb_m = lgb.LGBMClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.08,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1,
    )
    lgb_m.fit(X_df, y)  # use DataFrame so feature names are stored
    print(f"    LightGBM train acc: {accuracy_score(y, lgb_m.predict(X_df)):.4f}")
    models["lightgbm"] = lgb_m

    print("  Training CatBoost...")
    cat_m = CatBoostClassifier(
        iterations=300, depth=5, learning_rate=0.08, random_seed=42, verbose=0,
    )
    cat_m.fit(X, y)
    print(f"    CatBoost train acc: {accuracy_score(y, cat_m.predict(X)):.4f}")
    models["catboost"] = cat_m

    print("  Training Random Forest...")
    rf_m = RandomForestClassifier(n_estimators=200, max_depth=7, random_state=42)
    rf_m.fit(X, y)
    print(f"    RF train acc: {accuracy_score(y, rf_m.predict(X)):.4f}")
    models["rf"] = rf_m

    print("  Training Logistic Regression...")
    lr_m = LogisticRegression(max_iter=500, C=0.5, random_state=42)
    lr_m.fit(X_sc, y)
    print(f"    LR train acc: {accuracy_score(y, lr_m.predict(X_sc)):.4f}")
    models["lr"] = lr_m

    result = {
        "models":       models,
        "scaler":       scaler,
        "feature_cols": FEATURE_COLS,
        "feature_df":   X_df,  # store column names for LightGBM
    }
    os.makedirs("models", exist_ok=True)
    joblib.dump(result, MODEL_PATH)
    print(f"  All models saved -> {MODEL_PATH}")
    return result


def predict_match(home: str, away: str, neutral: bool, trained: dict) -> dict:
    from src.data.tournament_data import ELO_RATINGS, FIFA_RANKINGS
    elo_h = ELO_RATINGS.get(home, 1550)
    elo_a = ELO_RATINGS.get(away, 1550)
    r_h   = FIFA_RANKINGS.get(home, 60)
    r_a   = FIFA_RANKINGS.get(away, 60)

    def tf(team, feat):
        return float(TEAM_FEATURES.loc[team, feat]) if team in TEAM_FEATURES.index else 0.0

    row = {
        "home_elo": elo_h, "away_elo": elo_a, "elo_diff": elo_h - elo_a,
        "home_rank": r_h,  "away_rank": r_a,  "rank_diff": r_a - r_h,
        "neutral": int(neutral),
        "home_xg":  tf(home, "xg_per90"),    "away_xg":  tf(away, "xg_per90"),
        "home_poss": tf(home, "poss_pct"),    "home_star_power": tf(home, "star_power"),
        "away_star_power": tf(away, "star_power"),
        "home_offensive_str":    tf(home, "offensive_str"),
        "away_offensive_str":    tf(away, "offensive_str"),
        "home_defensive_str":    tf(home, "defensive_str"),
        "away_defensive_str":    tf(away, "defensive_str"),
        "home_historical_score": tf(home, "historical_score"),
        "away_historical_score": tf(away, "historical_score"),
        "home_pressure_score":   tf(home, "pressure_score"),
        "away_pressure_score":   tf(away, "pressure_score"),
        "home_chem_score":       tf(home, "chem_score"),
        "away_chem_score":       tf(away, "chem_score"),
        "home_coach_score":      tf(home, "coach_score"),
        "away_coach_score":      tf(away, "coach_score"),
        "home_pen_shootout_pct": tf(home, "pen_shootout_pct"),
        "away_pen_shootout_pct": tf(away, "pen_shootout_pct"),
    }
    X_np = np.array([[row[c] for c in trained["feature_cols"]]])
    X_df = pd.DataFrame(X_np, columns=trained["feature_cols"])
    X_sc = trained["scaler"].transform(X_np)

    models = trained["models"]
    probas = []
    probas.append(models["xgboost"].predict_proba(X_np)[0])
    probas.append(models["lightgbm"].predict_proba(X_df)[0])
    probas.append(models["catboost"].predict_proba(X_np)[0])
    probas.append(models["rf"].predict_proba(X_np)[0])
    probas.append(models["lr"].predict_proba(X_sc)[0])

    avg = np.mean(probas, axis=0)
    classes = models["xgboost"].classes_
    prob = {int(c): float(p) for c, p in zip(classes, avg)}
    return {
        "p_home": prob.get(0, 0.0),
        "p_draw": prob.get(1, 0.0),
        "p_away": prob.get(2, 0.0),
        "home": home, "away": away,
    }


if __name__ == "__main__":
    trained = build_and_train()
    r = predict_match("Argentina", "France", neutral=True, trained=trained)
    print(f"\nArgentina vs France: {r}")
