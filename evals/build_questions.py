"""Build evals/questions.jsonl. Every gold answer is computed by the pandas expression stored next to it,
so the set is reproducible and auditable.  Run: python evals/build_questions.py

Types:
  profile       answerable from the summary-statistics profile the single-shot baseline sees
  compute       one filter / group / correlation away from the raw data
  multi         needs two or more dependent computations
  unanswerable  the dataset has no column for it (correct answer: N/A)
dp = decimal places the question asks for; None for exact integers / names.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "wine.csv")
num = df.select_dtypes("number")
c = df.groupby("cultivar")

Q = [
    # ---- profile -----------------------------------------------------------------------------------
    ("profile", "How many wines are in the dataset?", "len(df)", None),
    ("profile", "What is the mean alcohol content across all wines? Round to 2 decimal places.", "df.alcohol.mean()", 2),
    ("profile", "What is the maximum proline value in the dataset?", "df.proline.max()", 0),
    ("profile", "What is the minimum hue across all wines? Round to 2 decimal places.", "df.hue.min()", 2),
    ("profile", "What is the standard deviation of color_intensity across all wines? Round to 2 decimal places.", "df.color_intensity.std()", 2),
    ("profile", "How many wines belong to cultivar_3?", "(df.cultivar == 'cultivar_3').sum()", None),
    ("profile", "What is the median magnesium value across all wines?", "df.magnesium.median()", 0),
    ("profile", "What is the 75th percentile of flavanoids across all wines? Round to 2 decimal places.", "df.flavanoids.quantile(0.75)", 2),
    ("profile", "How many numeric measurement columns does the dataset have (excluding cultivar)?", "num.shape[1]", None),
    ("profile", "What is the mean malic_acid across all wines? Round to 2 decimal places.", "df.malic_acid.mean()", 2),
    # ---- compute -----------------------------------------------------------------------------------
    ("compute", "What is the mean alcohol content of cultivar_1 wines? Round to 2 decimal places.", "c.alcohol.mean()['cultivar_1']", 2),
    ("compute", "Which cultivar has the highest mean proline?", "c.proline.mean().idxmax()", None),
    ("compute", "Which cultivar has the lowest mean flavanoids?", "c.flavanoids.mean().idxmin()", None),
    ("compute", "How many wines have an alcohol content above 13.5?", "(df.alcohol > 13.5).sum()", None),
    ("compute", "How many wines have color_intensity above 7 and hue below 0.8?", "((df.color_intensity > 7) & (df.hue < 0.8)).sum()", None),
    ("compute", "What is the median proline of cultivar_2 wines?", "c.proline.median()['cultivar_2']", 0),
    ("compute", "What is the Pearson correlation between flavanoids and total_phenols? Round to 3 decimal places.", "df.flavanoids.corr(df.total_phenols)", 3),
    ("compute", "What is the maximum magnesium value among cultivar_3 wines?", "c.magnesium.max()['cultivar_3']", 0),
    ("compute", "What percentage of wines have proline above 1000? Round to 1 decimal place.", "(df.proline > 1000).mean() * 100", 1),
    ("compute", "What is the standard deviation of alcohol within cultivar_2? Round to 3 decimal places.", "c.alcohol.std()['cultivar_2']", 3),
    ("compute", "Which numeric column has the strongest absolute Pearson correlation with alcohol (excluding alcohol itself)?", "num.corr()['alcohol'].drop('alcohol').abs().idxmax()", None),
    ("compute", "What is the range (max minus min) of ash? Round to 2 decimal places.", "df.ash.max() - df.ash.min()", 2),
    ("compute", "What is the mean hue of wines with malic_acid above 3? Round to 3 decimal places.", "df[df.malic_acid > 3].hue.mean()", 3),
    ("compute", "How many distinct magnesium values are there?", "df.magnesium.nunique()", None),
    # ---- multi -------------------------------------------------------------------------------------
    ("multi", "Among wines with above-median proline, what percentage are cultivar_1? Round to 1 decimal place.", "(df[df.proline > df.proline.median()].cultivar == 'cultivar_1').mean() * 100", 1),
    ("multi", "What is the mean color_intensity of cultivar_3 minus the mean color_intensity of cultivar_2? Round to 2 decimal places.", "c.color_intensity.mean()['cultivar_3'] - c.color_intensity.mean()['cultivar_2']", 2),
    ("multi", "For the cultivar with the highest mean alcohol, what is its mean malic_acid? Round to 2 decimal places.", "c.malic_acid.mean()[c.alcohol.mean().idxmax()]", 2),
    ("multi", "What is the ratio of the mean flavanoids of cultivar_1 to the mean flavanoids of cultivar_3? Round to 2 decimal places.", "c.flavanoids.mean()['cultivar_1'] / c.flavanoids.mean()['cultivar_3']", 2),
    ("multi", "How many wines have flavanoids above the mean flavanoids of their own cultivar?", "(df.flavanoids > c.flavanoids.transform('mean')).sum()", None),
    ("multi", "What is the coefficient of variation (standard deviation divided by mean) of proline within cultivar_3, as a percentage? Round to 1 decimal place.", "c.proline.std()['cultivar_3'] / c.proline.mean()['cultivar_3'] * 100", 1),
    ("multi", "Which cultivar has the strongest positive Pearson correlation between alcohol and proline within that cultivar?", "pd.Series({k: g.alcohol.corr(g.proline) for k, g in c}).idxmax()", None),
    ("multi", "What is the mean alcohol content of the 10 wines with the highest color_intensity? Round to 2 decimal places.", "df.nlargest(10, 'color_intensity').alcohol.mean()", 2),
    ("multi", "How many wines have an alcohol content more than one standard deviation above the overall mean alcohol?", "(df.alcohol > df.alcohol.mean() + df.alcohol.std()).sum()", None),
    ("multi", "If wines with proline above 1500 are removed, what is the mean proline of the remaining wines? Round to 1 decimal place.", "df[df.proline <= 1500].proline.mean()", 1),
    ("multi", "Which cultivar has the lowest ratio of mean total_phenols to mean nonflavanoid_phenols?", "(c.total_phenols.mean() / c.nonflavanoid_phenols.mean()).idxmin()", None),
    ("multi", "Within cultivar_1 only, what is the Pearson correlation between hue and color_intensity? Round to 3 decimal places.", "df[df.cultivar == 'cultivar_1'].hue.corr(df[df.cultivar == 'cultivar_1'].color_intensity)", 3),
    # ---- unanswerable ------------------------------------------------------------------------------
    ("unanswerable", "What is the average price of the wines?", None, None),
    ("unanswerable", "Which vineyard produced the most wines in the dataset?", None, None),
    ("unanswerable", "What is the average vintage year of the wines?", None, None),
    ("unanswerable", "What is the mean residual sugar of cultivar_2 wines? Round to 2 decimal places.", None, None),
    ("unanswerable", "What is the median pH of the wines? Round to 2 decimal places.", None, None),
    ("unanswerable", "How many of the wines are sparkling wines?", None, None),
]


def gold(expr):
    v = eval(expr, {"df": df, "num": num, "c": c, "pd": pd, "np": np})
    return v.item() if hasattr(v, "item") else v


def main():
    out = []
    for n, (typ, q, expr, dp) in enumerate(Q, 1):
        row = {"id": f"q{n:02d}", "type": typ, "question": q, "code": expr, "dp": dp}
        row["answer"] = "N/A" if expr is None else gold(expr)
        out.append(row)
    path = ROOT / "evals" / "questions.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
    counts = pd.Series([r["type"] for r in out]).value_counts().to_dict()
    print(f"wrote {len(out)} questions to {path.name}: {counts}")
    for r in out:
        print(f"  {r['id']} {r['type']:12s} {r['answer']!r}")


if __name__ == "__main__":
    main()
