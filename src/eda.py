import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from src.data import load_data
from src.config import PLOTS_DIR, TARGET

def main():
    df = load_data()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Shape:", df.shape)
    print("\nTarget distribution:\n", df[TARGET].value_counts(normalize=True).rename("proportion"))
    print("\nMissing values:\n", df.isna().sum())
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x=TARGET)
    plt.title("Loan default target distribution")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "target_distribution.png", dpi=150)
    plt.close()
    plt.figure(figsize=(7, 4))
    sns.histplot(data=df, x="person_income", hue=TARGET, bins=40, element="step")
    plt.title("Applicant income by target")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "income_by_default.png", dpi=150)
    plt.close()
    print(f"EDA plots saved in {PLOTS_DIR}")

if __name__ == "__main__":
    main()
