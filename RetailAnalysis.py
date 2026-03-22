import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import warnings
import os
from pathlib import Path

warnings.filterwarnings("ignore")

# ============================================================================
# SETUP: Create directories and load data
# ============================================================================

# Create 'res' folder if it doesn't exist
res_folder = Path("res")
res_folder.mkdir(exist_ok=True)
print(f"✅ Results folder ready: {res_folder.absolute()}")

# Collect CSV files from 'data' folder
data_folder = Path("data")
csv_files = {}

if data_folder.exists():
    print(f"\n📂 Loading CSV files from: {data_folder.absolute()}")
    for csv_file in data_folder.glob("*.csv"):
        print(f"   - Found: {csv_file.name}")
        csv_files[csv_file.stem] = csv_file
else:
    print(f"\n⚠️  Data folder not found at {data_folder.absolute()}")
    print("   Loading from current directory instead...")

# Dataset: https://www.kaggle.com/datasets/manjeetsingh/retaildataset
# Try to load from data folder first, then current directory
def load_csv(filename):
    # Try data folder first
    if data_folder.exists() and (data_folder / filename).exists():
        return pd.read_csv(data_folder / filename)
    # Fall back to current directory
    elif Path(filename).exists():
        return pd.read_csv(filename)
    else:
        raise FileNotFoundError(f"Could not find {filename} in data folder or current directory")

train    = load_csv("sales data-set.csv")
features = load_csv("Features data set.csv")
stores   = load_csv("stores data-set.csv")

# Fix IsHoliday: convert TRUE/FALSE strings to boolean
for df_ in [train, features]:
    df_["IsHoliday"] = df_["IsHoliday"].map({"TRUE": True, "FALSE": False, True: True, False: False})

df = train.merge(features, on=["Store", "Date", "IsHoliday"], how="left")
df = df.merge(stores, on="Store", how="left")

# Fix date parsing: data is in DD/MM/YYYY format
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
df["Week"]    = df["Date"].dt.isocalendar().week.astype(int)
df["Month"]   = df["Date"].dt.month
df["Year"]    = df["Date"].dt.year
df["Quarter"] = df["Date"].dt.quarter

markdown_cols = ["MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5"]
df[markdown_cols] = df[markdown_cols].fillna(0)
df["Total_Markdown"] = df[markdown_cols].sum(axis=1)
df["CPI"].fillna(df["CPI"].median(), inplace=True)
df["Unemployment"].fillna(df["Unemployment"].median(), inplace=True)

le = LabelEncoder()
df["Type_encoded"] = le.fit_transform(df["Type"])

df = df[df["Weekly_Sales"] > 0]

# ============================================================================
# EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================
print("\n" + "="*70)
print("EXPLORATORY DATA ANALYSIS - RETAIL SALES DATASET")
print("="*70)

print("\n📊 DATASET OVERVIEW:")
print(f"Shape: {df.shape}")
print(f"\nData Types:\n{df.dtypes}")
print(f"\nMissing Values:\n{df.isnull().sum()}")

print("\n📈 STATISTICAL SUMMARY:")
print(df[["Weekly_Sales", "Store", "Temperature", "Fuel_Price", "CPI", "Unemployment"]].describe())

print("\n🏪 STORE & DEPARTMENT STATISTICS:")
print(f"Number of Stores: {df['Store'].nunique()}")
print(f"Number of Departments: {df['Dept'].nunique()}")
print(f"Total Transactions: {len(df)}")
print(f"\nAverage Weekly Sales by Store (Top 10):")
store_sales = df.groupby("Store")["Weekly_Sales"].mean().sort_values(ascending=False).head(10)
print(store_sales)

print(f"\nAverage Weekly Sales by Department (Top 10):")
dept_sales = df.groupby("Dept")["Weekly_Sales"].mean().sort_values(ascending=False).head(10)
print(dept_sales)

print(f"\n📅 DATE RANGE: {df['Date'].min()} to {df['Date'].max()}")
print(f"📊 Weekly Sales Statistics:")
print(f"   Min: ${df['Weekly_Sales'].min():,.2f}")
print(f"   Mean: ${df['Weekly_Sales'].mean():,.2f}")
print(f"   Median: ${df['Weekly_Sales'].median():,.2f}")
print(f"   Max: ${df['Weekly_Sales'].max():,.2f}")
print(f"   Std Dev: ${df['Weekly_Sales'].std():,.2f}")

print("\n🏷️  MARKDOWN ANALYSIS:")
print(f"Average Total Markdown: ${df['Total_Markdown'].mean():,.2f}")
print(f"Weeks with Markdowns: {(df['Total_Markdown'] > 0).sum()} ({(df['Total_Markdown'] > 0).mean()*100:.1f}%)")

print("\n🎉 HOLIDAY IMPACT:")
holiday_impact = df.groupby("IsHoliday")[["Weekly_Sales"]].agg(["count", "mean", "min", "max"])
print(holiday_impact)

print("\n🏢 STORE TYPE ANALYSIS:")
type_analysis = df.groupby("Type")[["Weekly_Sales", "Size"]].agg(["count", "mean"])
print(type_analysis)

df = df[df["Weekly_Sales"] > 0]

features_used = ["Store", "Dept", "Week", "Month", "Year", "Quarter",
                 "IsHoliday", "Size", "Type_encoded", "Temperature",
                 "Fuel_Price", "CPI", "Unemployment", "Total_Markdown"]

X = df[features_used]
y = df["Weekly_Sales"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ============================================================================
# MACHINE LEARNING MODELS
# ============================================================================
print("\n" + "="*70)
print("MACHINE LEARNING MODEL TRAINING & EVALUATION")
print("="*70)

lr = LinearRegression()
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)

rf = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

# Add Gradient Boosting for better performance
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error

gb = GradientBoostingRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
gb.fit(X_train, y_train)
gb_preds = gb.predict(X_test)

# Calculate comprehensive metrics
from sklearn.metrics import mean_absolute_percentage_error

def get_metrics(y_true, y_pred, model_name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred)
    return {
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R² Score": r2,
        "MAPE (%)": mape
    }

results_list = [
    get_metrics(y_test, lr_preds, "Linear Regression"),
    get_metrics(y_test, rf_preds, "Random Forest"),
    get_metrics(y_test, gb_preds, "Gradient Boosting")
]
results_df = pd.DataFrame(results_list)
print("\n📊 MODEL PERFORMANCE COMPARISON:")
print(results_df.to_string(index=False))

# Best model analysis
best_model_idx = results_df["R² Score"].idxmax()
best_model_name = results_df.loc[best_model_idx, "Model"]
best_r2 = results_df.loc[best_model_idx, "R² Score"]
print(f"\n✅ BEST MODEL: {best_model_name} (R² = {best_r2:.4f})")

sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Retail Sales Forecasting — Analytical Dashboard", fontsize=17, fontweight="bold")

axes[0, 0].scatter(y_test[:1000], rf_preds[:1000], alpha=0.4, color="#457B9D", edgecolors="none", s=20)
axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", linewidth=1.5)
axes[0, 0].set_title(f"Random Forest: Actual vs Predicted\nR² = {r2_score(y_test, rf_preds):.3f}")
axes[0, 0].set_xlabel("Actual Weekly Sales ($)")
axes[0, 0].set_ylabel("Predicted Weekly Sales ($)")

importances = pd.Series(rf.feature_importances_, index=features_used).sort_values(ascending=True)
importances.plot(kind="barh", ax=axes[0, 1], color="#E76F51")
axes[0, 1].set_title("Feature Importance — Random Forest")
axes[0, 1].set_xlabel("Importance Score")

monthly_sales = df.groupby(["Year", "Month"])["Weekly_Sales"].sum().reset_index()
monthly_sales["Period"] = monthly_sales["Year"].astype(str) + "-" + monthly_sales["Month"].astype(str).str.zfill(2)
monthly_sales = monthly_sales.sort_values("Period")
axes[1, 0].plot(range(len(monthly_sales)), monthly_sales["Weekly_Sales"],
                marker=".", linewidth=1.5, color="#2A9D8F")
axes[1, 0].set_title("Total Weekly Sales Over Time (Aggregated by Month)")
axes[1, 0].set_xlabel("Time Period")
axes[1, 0].set_ylabel("Total Sales ($)")
axes[1, 0].tick_params(axis="x", labelbottom=False)

holiday_avg = df.groupby("IsHoliday")["Weekly_Sales"].mean()
axes[1, 1].bar(["Non-Holiday", "Holiday"], holiday_avg.values, color=["#ADB5BD", "#F4A261"])
axes[1, 1].set_title("Average Weekly Sales: Holiday vs Non-Holiday")
axes[1, 1].set_ylabel("Avg Weekly Sales ($)")
for i, v in enumerate(holiday_avg.values):
    axes[1, 1].text(i, v * 1.01, f"${v:,.0f}", ha="center", fontsize=10)

plt.tight_layout()
dash_path = res_folder / "retail_forecasting_dashboard.png"
plt.savefig(dash_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"\n✅ Dashboard saved to: {dash_path}")

# ============================================================================
# ADVANCED VISUALIZATIONS - EDA & MODEL COMPARISON
# ============================================================================
# Create comprehensive EDA visualization
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Exploratory Data Analysis - Distributions & Correlations", fontsize=16, fontweight="bold")

# Sales distribution
axes[0, 0].hist(df["Weekly_Sales"], bins=50, color="#457B9D", alpha=0.7, edgecolor="black")
axes[0, 0].set_title("Weekly Sales Distribution")
axes[0, 0].set_xlabel("Sales ($)")
axes[0, 0].set_ylabel("Frequency")

# Temperature vs Sales
axes[0, 1].scatter(df["Temperature"], df["Weekly_Sales"], alpha=0.3, s=10, color="#E76F51")
axes[0, 1].set_title("Temperature vs Weekly Sales")
axes[0, 1].set_xlabel("Temperature (°F)")
axes[0, 1].set_ylabel("Sales ($)")

# Fuel Price vs Sales
axes[0, 2].scatter(df["Fuel_Price"], df["Weekly_Sales"], alpha=0.3, s=10, color="#2A9D8F")
axes[0, 2].set_title("Fuel Price vs Weekly Sales")
axes[0, 2].set_xlabel("Fuel Price ($)")
axes[0, 2].set_ylabel("Sales ($)")

# CPI vs Sales
axes[1, 0].scatter(df["CPI"], df["Weekly_Sales"], alpha=0.3, s=10, color="#F4A261")
axes[1, 0].set_title("CPI vs Weekly Sales")
axes[1, 0].set_xlabel("CPI")
axes[1, 0].set_ylabel("Sales ($)")

# Unemployment vs Sales
axes[1, 1].scatter(df["Unemployment"], df["Weekly_Sales"], alpha=0.3, s=10, color="#E63946")
axes[1, 1].set_title("Unemployment vs Weekly Sales")
axes[1, 1].set_xlabel("Unemployment (%)")
axes[1, 1].set_ylabel("Sales ($)")

# Markdown vs Sales
axes[1, 2].scatter(df["Total_Markdown"], df["Weekly_Sales"], alpha=0.3, s=10, color="#A8DADC")
axes[1, 2].set_title("Total Markdown vs Weekly Sales")
axes[1, 2].set_xlabel("Markdown ($)")
axes[1, 2].set_ylabel("Sales ($)")

plt.tight_layout()
eda_path = res_folder / "eda_analysis.png"
plt.savefig(eda_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"✅ EDA analysis saved to: {eda_path}")

# Model comparison visualization
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
fig.suptitle("Machine Learning Model Comparison", fontsize=16, fontweight="bold")

# Model performance metrics
models = results_df["Model"].values
metrics_data = {
    "R² Score": results_df["R² Score"].values,
    "RMSE": results_df["RMSE"].values / 1000,  # Convert to thousands
    "MAE": results_df["MAE"].values / 1000
}

x = np.arange(len(models))
width = 0.25

for idx, (metric, values) in enumerate(metrics_data.items()):
    if metric == "R² Score":
        axes[0].bar(x + idx*width, values, width, label=metric, alpha=0.8)

axes[0].set_ylabel("Score")
axes[0].set_title("Model Performance - R² Score")
axes[0].set_xticks(x + width)
axes[0].set_xticklabels(models, rotation=15, ha="right")
axes[0].legend()
axes[0].grid(axis="y", alpha=0.3)

# Residuals for best model
if best_model_name == "Random Forest":
    residuals = y_test - rf_preds
elif best_model_name == "Gradient Boosting":
    residuals = y_test - gb_preds
else:
    residuals = y_test - lr_preds

axes[1].hist(residuals, bins=50, color="#2A9D8F", alpha=0.7, edgecolor="black")
axes[1].set_title(f"Residuals Distribution - {best_model_name}")
axes[1].set_xlabel("Residuals ($)")
axes[1].set_ylabel("Frequency")
axes[1].axvline(x=0, color="r", linestyle="--", linewidth=2)

plt.tight_layout()
model_path = res_folder / "model_comparison.png"
plt.savefig(model_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"✅ Model comparison saved to: {model_path}")

export = X_test.copy()
export["Actual_Sales"] = y_test.values
export["RF_Predicted"] = rf_preds
export["GB_Predicted"] = gb_preds
export["LR_Predicted"] = lr_preds
export["RF_Error"] = export["Actual_Sales"] - export["RF_Predicted"]
export["GB_Error"] = export["Actual_Sales"] - export["GB_Predicted"]
pred_path = res_folder / "predictions_export.csv"
export.to_csv(pred_path, index=False)
print(f"✅ Predictions exported to: {pred_path} (Power BI ready)")

# ============================================================================
# FINAL SUMMARY REPORT
# ============================================================================
print("\n" + "="*70)
print("FINAL ANALYSIS SUMMARY")
print("="*70)
print(f"\n📊 Dataset Characteristics:")
print(f"   - Total Records: {len(df):,}")
print(f"   - Training Set: {len(X_train):,} samples")
print(f"   - Test Set: {len(X_test):,} samples")
print(f"   - Number of Features: {len(features_used)}")

print(f"\n💡 Key Insights:")
print(f"   - Sales Range: ${df['Weekly_Sales'].min():,.0f} - ${df['Weekly_Sales'].max():,.0f}")
print(f"   - Average Sales: ${df['Weekly_Sales'].mean():,.0f}")
print(f"   - Holiday Impact: {holiday_avg[True]/holiday_avg[False]*100:.1f}% of non-holiday sales")
print(f"   - Weeks with Promotions: {(df['Total_Markdown'] > 0).mean()*100:.1f}%")

print(f"\n🏆 Best Performing Model: {best_model_name}")
print(f"   - R² Score: {best_r2:.4f}")
if best_model_name == "Random Forest":
    print(f"   - MAE: ${results_df.loc[best_model_idx, 'MAE']:,.0f}")
    print(f"   - RMSE: ${results_df.loc[best_model_idx, 'RMSE']:,.0f}")
elif best_model_name == "Gradient Boosting":
    print(f"   - MAE: ${results_df.loc[best_model_idx, 'MAE']:,.0f}")
    print(f"   - RMSE: ${results_df.loc[best_model_idx, 'RMSE']:,.0f}")

print(f"\n📁 Output Files Generated in 'res' folder:")
print(f"   - {res_folder / 'retail_forecasting_dashboard.png'}")
print(f"   - {res_folder / 'eda_analysis.png'}")
print(f"   - {res_folder / 'model_comparison.png'}")
print(f"   - {res_folder / 'predictions_export.csv'}")

if csv_files:
    print(f"\n📂 CSV Files Found in 'data' folder:")
    for name, path in csv_files.items():
        print(f"   - {name}: {path}")

print("\n" + "="*70 + "\n")