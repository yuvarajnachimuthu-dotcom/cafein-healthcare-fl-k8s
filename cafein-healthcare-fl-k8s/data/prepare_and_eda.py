import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ks_2samp

os.makedirs("data/partitions", exist_ok=True)
os.makedirs("docs", exist_ok=True)
np.random.seed(42)

def generate_synthetic_healthcare_data(n_samples=1500):
    age = np.random.randint(21, 80, n_samples)
    bmi = np.round(np.random.normal(31.5, 6.5, n_samples).clip(18, 55), 1)
    glucose = np.round(np.random.normal(120, 30, n_samples).clip(60, 220), 1)
    blood_pressure = np.round(np.random.normal(72, 12, n_samples).clip(40, 120), 1)
    insulin = np.round(np.random.exponential(85, n_samples).clip(15, 400), 1)
    pedigree = np.round(np.random.gamma(2.0, 0.25, n_samples).clip(0.08, 2.4), 3)

    logit = (
        0.045 * (glucose - 110)
        + 0.06 * (bmi - 28)
        + 0.03 * (age - 40)
        + 0.5 * (pedigree - 0.5)
        + np.random.normal(0, 0.5, n_samples)
    )
    prob = 1 / (1 + np.exp(-logit))
    outcome = (prob > 0.5).astype(int)

    df = pd.DataFrame({
        "age": age,
        "bmi": bmi,
        "glucose": glucose,
        "blood_pressure": blood_pressure,
        "insulin": insulin,
        "pedigree": pedigree,
        "outcome": outcome
    })
    df.to_csv("data/global_healthcare.csv", index=False)
    return df

def run_eda_and_partition(df):
    print("=== Global Dataset Summary Statistics ===")
    print(df.describe().round(2))

    plt.figure(figsize=(8, 6))
    sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Clinical Biomarker Correlation Matrix")
    plt.tight_layout()
    plt.savefig("docs/eda_correlation.png")
    plt.close()

    df_sorted = df.sort_values(by=["age", "glucose"]).reset_index(drop=True)
    hospitals = {
        "hospital_a": df_sorted.iloc[0:500],
        "hospital_b": df_sorted.iloc[500:1000],
        "hospital_c": df_sorted.iloc[1000:1500]
    }

    for name, part in hospitals.items():
        part.to_csv(f"data/partitions/{name}.csv", index=False)
        print(f"Saved {name}.csv | Rows: {len(part)} | Positive Rate: {part['outcome'].mean():.2%}")

    ks_stat, p_val = ks_2samp(hospitals["hospital_a"]["glucose"], hospitals["hospital_c"]["glucose"])
    print(f"\nKS-Test (Glucose: Hospital A vs C): stat={ks_stat:.3f}, p-value={p_val:.4e}")

if __name__ == "__main__":
    data = generate_synthetic_healthcare_data()
    run_eda_and_partition(data)
