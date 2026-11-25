"""Rebuild data/wine.csv from the UCI Wine Recognition dataset bundled with scikit-learn (no download needed).
178 wines from three Italian cultivars, 13 chemical measurements each. Run: python data/build_dataset.py"""
from pathlib import Path

from sklearn.datasets import load_wine

df = load_wine(as_frame=True).frame
df.insert(0, "cultivar", df.pop("target").map({0: "cultivar_1", 1: "cultivar_2", 2: "cultivar_3"}))
df = df.rename(columns={"od280/od315_of_diluted_wines": "od280_od315"})
df.to_csv(Path(__file__).with_name("wine.csv"), index=False)
print(df.shape)
