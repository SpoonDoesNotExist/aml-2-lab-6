"""Train variant B (fare regression) and save the fitted model for the image."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch"]


def prepare(frame: pd.DataFrame, age_median: float, columns: list[str]) -> pd.DataFrame:
    features = frame[FEATURES].copy()
    features["Age"] = features["Age"].fillna(age_median)
    return pd.get_dummies(features, columns=["Sex"], dtype=int).reindex(
        columns=columns, fill_value=0
    )


def main() -> None:
    data = pd.read_csv(BASE / "titanic.csv")
    train, test = train_test_split(data, test_size=0.2, random_state=42)
    median = float(train["Age"].median())
    columns = list(pd.get_dummies(train[FEATURES], columns=["Sex"]).columns)
    model = Ridge(alpha=10.0)
    model.fit(prepare(train, median, columns), train["Fare"])
    mae = mean_absolute_error(test["Fare"], model.predict(prepare(test, median, columns)))
    print(f"Train rows: {len(train)}, test rows: {len(test)}, MAE: {mae:.2f}")
    # Refit on all rows for the delivered artifact.
    median = float(data["Age"].median())
    columns = list(pd.get_dummies(data[FEATURES], columns=["Sex"]).columns)
    model.fit(prepare(data, median, columns), data["Fare"])
    joblib.dump({"model": model, "age_median": median, "columns": columns}, BASE / "app/model.pkl")


if __name__ == "__main__":
    main()
