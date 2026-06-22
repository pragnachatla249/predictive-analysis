"""
Predictive Analytics Using Historical Data
==========================================
Thiranex Project #3 - Forecast future trends using regression & time-series models
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────
# 1. GENERATE SAMPLE HISTORICAL DATASET
# ─────────────────────────────────────────

def generate_dataset():
    """Simulate 3 years of monthly sales data with trend + seasonality + noise."""
    np.random.seed(42)
    months = pd.date_range(start="2022-01-01", periods=36, freq="MS")
    trend = np.linspace(100, 280, 36)
    seasonality = 30 * np.sin(2 * np.pi * np.arange(36) / 12)
    noise = np.random.normal(0, 10, 36)
    sales = trend + seasonality + noise

    df = pd.DataFrame({"Date": months, "Sales": sales.round(2)})
    df["Month_Index"] = np.arange(len(df))
    df["Month"] = df["Date"].dt.month
    df["Year"] = df["Date"].dt.year
    return df


# ─────────────────────────────────────────
# 2. DATA CLEANING & PREPROCESSING
# ─────────────────────────────────────────

def preprocess_data(df):
    """Clean, inspect, and prepare data for modeling."""
    print("=" * 55)
    print("  STEP 1 — DATA CLEANING & PREPROCESSING")
    print("=" * 55)
    print(f"\n  Shape         : {df.shape}")
    print(f"  Date Range    : {df['Date'].min().date()} → {df['Date'].max().date()}")
    print(f"  Missing Values: {df.isnull().sum().sum()}")
    print(f"\n  Sales Stats:")
    print(f"    Min    : {df['Sales'].min():.2f}")
    print(f"    Max    : {df['Sales'].max():.2f}")
    print(f"    Mean   : {df['Sales'].mean():.2f}")
    print(f"    Std Dev: {df['Sales'].std():.2f}")

    # Remove outliers using IQR
    Q1, Q3 = df["Sales"].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    df = df[(df["Sales"] >= Q1 - 1.5 * IQR) & (df["Sales"] <= Q3 + 1.5 * IQR)]
    print(f"\n  After outlier removal: {len(df)} rows kept\n")
    return df.reset_index(drop=True)


# ─────────────────────────────────────────
# 3. MODEL 1 — LINEAR REGRESSION
# ─────────────────────────────────────────

def linear_regression_model(df):
    """Fit a simple linear regression on time index."""
    print("=" * 55)
    print("  STEP 2 — LINEAR REGRESSION MODEL")
    print("=" * 55)

    X = df[["Month_Index"]]
    y = df["Sales"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)

    print(f"\n  Coefficient : {model.coef_[0]:.4f}")
    print(f"  Intercept   : {model.intercept_:.4f}")
    print(f"\n  Evaluation on Test Set:")
    print(f"    MAE  : {mae:.2f}")
    print(f"    RMSE : {rmse:.2f}")
    print(f"    R²   : {r2:.4f}\n")

    return model, X_test, y_test, y_pred


# ─────────────────────────────────────────
# 4. MODEL 2 — POLYNOMIAL REGRESSION
# ─────────────────────────────────────────

def polynomial_regression_model(df, degree=3):
    """Fit polynomial regression to capture non-linear trends."""
    print("=" * 55)
    print(f"  STEP 3 — POLYNOMIAL REGRESSION (degree={degree})")
    print("=" * 55)

    X = df[["Month_Index"]]
    y = df["Sales"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    poly = PolynomialFeatures(degree=degree)
    X_train_p = poly.fit_transform(X_train)
    X_test_p  = poly.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_p, y_train)
    y_pred = model.predict(X_test_p)

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)

    print(f"\n  Evaluation on Test Set:")
    print(f"    MAE  : {mae:.2f}")
    print(f"    RMSE : {rmse:.2f}")
    print(f"    R²   : {r2:.4f}\n")

    return model, poly, X_test, y_test, y_pred


# ─────────────────────────────────────────
# 5. MODEL 3 — TIME-SERIES (MOVING AVERAGE)
# ─────────────────────────────────────────

def moving_average_forecast(df, window=3, steps=6):
    """Simple moving average for short-term time-series forecasting."""
    print("=" * 55)
    print(f"  STEP 4 — MOVING AVERAGE FORECAST (window={window})")
    print("=" * 55)

    sales = df["Sales"].values
    ma = pd.Series(sales).rolling(window=window).mean().values

    # Forecast next `steps` months
    forecast = []
    history  = list(sales[-window:])
    for _ in range(steps):
        next_val = np.mean(history[-window:])
        forecast.append(round(next_val, 2))
        history.append(next_val)

    last_date = df["Date"].max()
    future_dates = pd.date_range(start=last_date + pd.offsets.MonthBegin(1), periods=steps, freq="MS")

    forecast_df = pd.DataFrame({"Date": future_dates, "Forecast": forecast})

    print(f"\n  {steps}-Month Future Forecast:")
    for _, row in forecast_df.iterrows():
        print(f"    {row['Date'].strftime('%b %Y')}  →  {row['Forecast']:.2f}")
    print()

    return ma, forecast_df


# ─────────────────────────────────────────
# 6. VISUALIZE RESULTS
# ─────────────────────────────────────────

def visualize_results(df, lr_preds, poly_preds, X_test, ma, forecast_df):
    """Create a comprehensive 4-panel results dashboard."""
    fig = plt.figure(figsize=(16, 11))
    fig.patch.set_facecolor("#0f172a")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.3)

    BLUE  = "#38bdf8"
    GREEN = "#4ade80"
    AMBER = "#fbbf24"
    PINK  = "#f472b6"
    BG    = "#1e293b"
    TEXT  = "#e2e8f0"
    GRID  = "#334155"

    def style_ax(ax, title):
        ax.set_facecolor(BG)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID)
        ax.tick_params(colors=TEXT, labelsize=8)
        ax.set_title(title, color=TEXT, fontsize=10, fontweight="bold", pad=10)
        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.grid(color=GRID, linewidth=0.5, linestyle="--", alpha=0.6)

    # ── Panel 1: Raw Historical Data ──
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(df["Date"], df["Sales"], color=BLUE, linewidth=1.8, marker="o", markersize=3)
    ax1.fill_between(df["Date"], df["Sales"], alpha=0.15, color=BLUE)
    style_ax(ax1, "Historical Sales Data")
    ax1.set_ylabel("Sales")

    # ── Panel 2: Linear vs Polynomial Fit ──
    ax2 = fig.add_subplot(gs[0, 1])
    test_idx = X_test["Month_Index"].values
    test_dates = df["Date"].iloc[test_idx]

    ax2.plot(df["Date"], df["Sales"], color=BLUE, linewidth=1.5, label="Actual", alpha=0.7)
    ax2.plot(test_dates, lr_preds,   color=AMBER, linewidth=2,   label="Linear Reg", linestyle="--")
    ax2.plot(test_dates, poly_preds, color=GREEN, linewidth=2,   label="Poly Reg",   linestyle="-.")
    ax2.legend(fontsize=7, facecolor=BG, labelcolor=TEXT, framealpha=0.8)
    style_ax(ax2, "Regression Model Predictions")
    ax2.set_ylabel("Sales")

    # ── Panel 3: Moving Average + Forecast ──
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(df["Date"], df["Sales"], color=BLUE,  linewidth=1.5, label="Actual",  alpha=0.7)
    ax3.plot(df["Date"], ma,          color=AMBER, linewidth=2,   label="3M MA",   alpha=0.9)
    ax3.plot(forecast_df["Date"], forecast_df["Forecast"],
             color=PINK, linewidth=2.2, marker="D", markersize=4, linestyle="--", label="Forecast")
    ax3.axvline(x=df["Date"].max(), color=GRID, linewidth=1, linestyle=":")
    ax3.legend(fontsize=7, facecolor=BG, labelcolor=TEXT, framealpha=0.8)
    style_ax(ax3, "Moving Average + 6-Month Forecast")
    ax3.set_ylabel("Sales")

    # ── Panel 4: Model Accuracy Comparison ──
    ax4 = fig.add_subplot(gs[1, 1])
    models  = ["Linear\nRegression", "Polynomial\nRegression"]
    r2_vals = [
        r2_score(df["Sales"].iloc[X_test.index], lr_preds),
        r2_score(df["Sales"].iloc[X_test.index], poly_preds),
    ]
    colors = [AMBER, GREEN]
    bars = ax4.bar(models, [v * 100 for v in r2_vals], color=colors, width=0.4,
                   edgecolor=GRID, linewidth=0.8)
    for bar, val in zip(bars, r2_vals):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f"{val:.4f}", ha="center", va="bottom", color=TEXT, fontsize=9, fontweight="bold")
    ax4.set_ylim(0, 105)
    ax4.set_ylabel("R² Score (%)")
    style_ax(ax4, "Model Accuracy (R² Score)")

    fig.suptitle("Predictive Analytics Dashboard — Sales Forecasting",
                 color=TEXT, fontsize=14, fontweight="bold", y=0.98)

    plt.savefig("results_dashboard.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.show()
    print("  ✅  Dashboard saved → results_dashboard.png\n")


# ─────────────────────────────────────────
# 7. MAIN PIPELINE
# ─────────────────────────────────────────

def main():
    print("\n" + "=" * 55)
    print("  PREDICTIVE ANALYTICS — THIRANEX PROJECT #3")
    print("=" * 55 + "\n")

    # Step 1 – Load & clean
    df = generate_dataset()
    df = preprocess_data(df)

    # Step 2 – Linear Regression
    lr_model, X_test_lr, y_test_lr, lr_preds = linear_regression_model(df)

    # Step 3 – Polynomial Regression
    poly_model, poly_tf, X_test_p, y_test_p, poly_preds = polynomial_regression_model(df)

    # Step 4 – Moving Average Forecast
    ma, forecast_df = moving_average_forecast(df, window=3, steps=6)

    # Step 5 – Visualize
    print("=" * 55)
    print("  STEP 5 — VISUALIZATION")
    print("=" * 55 + "\n")
    visualize_results(df, lr_preds, poly_preds, X_test_lr, ma, forecast_df)

    print("=" * 55)
    print("  PROJECT COMPLETE ✅")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()