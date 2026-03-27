

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from prophet import Prophet
import warnings

warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def generate_wildlife_data(start='2020-01-01', months=60):
    print("Generating wildlife movement data...")

    dates = pd.date_range(start=start, periods=months, freq='M')

    base_trend = np.linspace(100, 180, months)

    seasonal_effect = []
    for i in range(months):
        month = (i % 12) + 1
        if month in [3, 4, 5]:
            effect = 40
        elif month in [9, 10, 11]:
            effect = 35
        elif month in [6, 7, 8]:
            effect = 15
        else:
            effect = -20
        seasonal_effect.append(effect)

    seasonal_vals = np.array(seasonal_effect)
    random_noise = np.random.normal(0, 8, months)

    crossings = base_trend + seasonal_vals + random_noise
    crossings = np.maximum(crossings, 20)

    df = pd.DataFrame({
        'ds': dates,
        'y': crossings
    })

    df['species_count'] = np.random.poisson(12, months) + crossings * 0.05
    df['habitat_score'] = np.clip(50 + crossings * 0.3 + np.random.normal(0, 5, months), 0, 100)

    print(f"Created {len(df)} months of data from {df['ds'].min()} to {df['ds'].max()}")
    print(f"Crossing range: {df['y'].min():.1f} to {df['y'].max():.1f} per month\n")

    return df


def build_model(data):
    print("Building Prophet model...")

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=False,
        daily_seasonality=False,
        seasonality_mode='additive',
        changepoint_prior_scale=0.05,
        interval_width=0.95
    )

    model.fit(data[['ds', 'y']])
    print("Model trained\n")

    return model


def make_predictions(model, data, future_months=12):
    print(f"Forecasting next {future_months} months...")

    future = model.make_future_dataframe(periods=future_months, freq='M')
    predictions = model.predict(future)

    print("Forecast complete\n")
    return predictions


def plot_trend(data, predictions, model):
    print("Creating trend plot...")

    fig, ax = plt.subplots(figsize=(14, 7))

    ax.plot(data['ds'], data['y'], 'o', color='#2E86AB',
            markersize=6, label='Observed Crossings', alpha=0.7)

    ax.plot(predictions['ds'], predictions['trend'],
            color='#A23B72', linewidth=2.5, label='Trend')

    forecast_mask = predictions['ds'] > data['ds'].max()

    ax.plot(predictions.loc[forecast_mask, 'ds'],
            predictions.loc[forecast_mask, 'yhat'],
            color='#F18F01', linewidth=2.5,
            linestyle='--', label='Forecast')

    ax.fill_between(predictions.loc[forecast_mask, 'ds'],
                    predictions.loc[forecast_mask, 'yhat_lower'],
                    predictions.loc[forecast_mask, 'yhat_upper'],
                    alpha=0.2, color='#F18F01', label='95% Confidence')

    ax.set_xlabel('Time Period', fontsize=12, fontweight='bold')
    ax.set_ylabel('Wildlife Crossings', fontsize=12, fontweight='bold')
    ax.set_title('Wildlife Movement Trend Analysis & Forecast\nCorridor Usage Over Time',
                 fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper left', frameon=True, shadow=True)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('trend_plot.png', dpi=300, bbox_inches='tight')
    print("Saved: trend_plot.png\n")
    plt.close()


def plot_seasonality(predictions):
    print("Creating seasonality plots...")

    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    if 'yearly' in predictions.columns:
        axes[0].plot(predictions['ds'], predictions['yearly'],
                     color='#06A77D', linewidth=2)
        axes[0].fill_between(predictions['ds'], predictions['yearly'],
                             alpha=0.3, color='#06A77D')
        axes[0].set_title('Yearly Seasonal Pattern',
                          fontsize=13, fontweight='bold', pad=15)
        axes[0].set_xlabel('Month', fontsize=11)
        axes[0].set_ylabel('Seasonal Effect', fontsize=11)
        axes[0].grid(True, alpha=0.3)
        axes[0].axhline(y=0, color='red', linestyle='--', alpha=0.5)

    temp_df = predictions.copy()
    temp_df['month'] = temp_df['ds'].dt.month
    monthly_vals = temp_df.groupby('month')['yearly'].mean() if 'yearly' in temp_df.columns else None

    if monthly_vals is not None:
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                  'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        bar_colors = ['#E63946' if x < 0 else '#06A77D' for x in monthly_vals.values]

        bars = axes[1].bar(range(1, 13), monthly_vals.values, color=bar_colors,
                           alpha=0.7, edgecolor='black')
        axes[1].set_xticks(range(1, 13))
        axes[1].set_xticklabels(months)
        axes[1].set_title('Monthly Seasonal Impact\nGreen = Increased Activity | Red = Decreased Activity',
                          fontsize=13, fontweight='bold', pad=15)
        axes[1].set_xlabel('Month', fontsize=11)
        axes[1].set_ylabel('Average Effect', fontsize=11)
        axes[1].axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        axes[1].grid(True, alpha=0.3, axis='y')

        for i, bar in enumerate(bars):
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2., h,
                         f'{h:.1f}',
                         ha='center', va='bottom' if h > 0 else 'top',
                         fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig('seasonality_plot.png', dpi=300, bbox_inches='tight')
    print("Saved: seasonality_plot.png\n")
    plt.close()


def print_summary(data, predictions, model):
    print("=" * 70)
    print("ANALYSIS SUMMARY")
    print("=" * 70)

    print("\nData Overview:")
    print(
        f"  Period: {len(data)} months ({data['ds'].min().strftime('%b %Y')} to {data['ds'].max().strftime('%b %Y')})")
    print(f"  Average crossings: {data['y'].mean():.2f}")
    print(f"  Range: {data['y'].min():.2f} to {data['y'].max():.2f}")

    print("\nTrend:")
    start_trend = predictions.loc[0, 'trend']
    end_trend = predictions.loc[len(data) - 1, 'trend']
    change_pct = ((end_trend - start_trend) / start_trend) * 100
    print(f"  Direction: {'Increasing' if change_pct > 0 else 'Decreasing'}")
    print(f"  Total change: {change_pct:+.2f}%")

    print("\nSeasonality:")
    if 'yearly' in predictions.columns:
        temp_df = predictions.copy()
        temp_df['month'] = temp_df['ds'].dt.month
        seasonal_stats = temp_df.groupby('month')['yearly'].mean()
        peak = seasonal_stats.idxmax()
        low = seasonal_stats.idxmin()

        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                       'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

        print(f"Peak month: {month_names[peak]} (+{seasonal_stats[peak]:.2f})")
        print(f"Low month: {month_names[low]} ({seasonal_stats[low]:.2f})")

    future_data = predictions[predictions['ds'] > data['ds'].max()]
    if len(future_data) > 0:
        print(f"\nForecast:")
        print(f"Horizon: {len(future_data)} months")
        print(f"Expected average: {future_data['yhat'].mean():.2f} crossings")

    print("\n" + "=" * 70 + "\n")


def run_analysis():
    print("\n" + "=" * 70)
    print("WILDLIFE CORRIDOR PROPHET ANALYSIS")
    print("=" * 70 + "\n")

    wildlife_df = generate_wildlife_data(start='2020-01-01', months=60)
    wildlife_df.to_csv('corridor_data.csv', index=False)
    print("Saved: corridor_data.csv\n")

    prophet_model = build_model(wildlife_df)

    forecast = make_predictions(prophet_model, wildlife_df, future_months=12)
    forecast.to_csv('forecast_data.csv', index=False)
    print("Saved: forecast_data.csv\n")

    plot_trend(wildlife_df, forecast, prophet_model)
    plot_seasonality(forecast)

    print_summary(wildlife_df, forecast, prophet_model)

    print("Analysis complete!")
    print("\nGenerated files:")
    print("corridor_data.csv")
    print("forecast_data.csv")
    print("trend_plot.png")
    print("seasonality_plot.png")


if __name__ == "__main__":
    run_analysis()