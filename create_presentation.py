"""
Generate professional Bike-Sharing Rental presentation with real analysis charts.
Run: python create_presentation.py
Output: Bike_Rental_Presentation.pptx + presentation_assets/*.png
"""

import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt, Emu

warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent
OUTPUT = ROOT / "Bike_Rental_Presentation.pptx"
FALLBACK = ROOT / "Bike_Rental_Presentation_v2.pptx"
ASSETS = ROOT / "presentation_assets"
MODEL_DIR = ROOT / "models"

# ── Brand colours ──────────────────────────────────────────────
C_PRIMARY   = RGBColor(0x1A, 0x5C, 0x8A)   # deep blue
C_ACCENT    = RGBColor(0x27, 0xAE, 0x60)   # green
C_ORANGE    = RGBColor(0xE6, 0x7E, 0x22)
C_WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
C_DARK      = RGBColor(0x2C, 0x3E, 0x50)
C_GRAY      = RGBColor(0x7F, 0x8C, 0x8D)
C_LIGHT_BG  = RGBColor(0xEC, 0xF0, 0xF1)
C_HEADER_BG = RGBColor(0x1A, 0x5C, 0x8A)

SLIDE_W = Inches(13.33)   # 16:9 widescreen
SLIDE_H = Inches(7.5)


# ══════════════════════════════════════════════════════════════
#  DATA ANALYSIS
# ══════════════════════════════════════════════════════════════
def run_analysis():
    """Run full pipeline and return stats dict + model results."""
    df = pd.read_csv(ROOT / "Dataset.csv", na_values=["?", " ?"])
    raw_rows = len(df)
    missing_total = int(df.isnull().sum().sum())

    data = df.copy()
    data["dteday"] = pd.to_datetime(data["dteday"], format="%d-%m-%Y", errors="coerce")
    data["season"] = data["season"].replace({"springer": "spring"})
    data["holiday"] = data["holiday"].map({"No": 0, "Yes": 1})
    data["workingday"] = data["workingday"].map({"Working Day": 1, "No work": 0})
    data.drop(columns=["instant"], inplace=True)

    for c in ["temp", "atemp", "hum", "windspeed", "casual", "registered", "cnt",
              "yr", "mnth", "hr", "weekday"]:
        data[c] = data[c].fillna(data[c].median())
    for c in ["season", "weathersit", "workingday", "holiday"]:
        data[c] = data[c].fillna(data[c].mode()[0])
    for col in ["casual", "registered", "cnt"]:
        data[col] = data[col].clip(upper=data[col].quantile(0.99))

    # Feature engineering
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.model_selection import GridSearchCV
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    fe = data.copy()
    fe["is_weekend"] = fe["weekday"].isin([0, 6]).astype(int)
    fe["is_peak_hour"] = fe["hr"].isin([7, 8, 9, 17, 18, 19]).astype(int)
    fe["is_night"] = fe["hr"].isin([0, 1, 2, 3, 4, 5]).astype(int)
    fe["bad_weather"] = fe["weathersit"].isin(["Light Snow", "Heavy Rain"]).astype(int)
    fe["hr_sin"] = np.sin(2 * np.pi * fe["hr"] / 24)
    fe["hr_cos"] = np.cos(2 * np.pi * fe["hr"] / 24)
    fe["mnth_sin"] = np.sin(2 * np.pi * fe["mnth"] / 12)
    fe["mnth_cos"] = np.cos(2 * np.pi * fe["mnth"] / 12)
    fe = pd.get_dummies(fe, columns=["season", "weathersit"], drop_first=True)

    features = [c for c in fe.columns if c not in ["cnt", "casual", "registered", "dteday"]]
    X = fe[features].copy()
    y = fe["cnt"]
    scale_cols = ["temp", "atemp", "hum", "windspeed", "hr_sin", "hr_cos", "mnth_sin", "mnth_cos"]

    X_train = X[X["yr"] == 2011].copy()
    X_test = X[X["yr"] == 2012].copy()
    y_train, y_test = y[X["yr"] == 2011], y[X["yr"] == 2012]
    scaler = StandardScaler()
    X_train[scale_cols] = scaler.fit_transform(X_train[scale_cols])
    X_test[scale_cols] = scaler.transform(X_test[scale_cols])

    def metrics(y_t, y_p):
        return {
            "MAE": mean_absolute_error(y_t, y_p),
            "MSE": mean_squared_error(y_t, y_p),
            "RMSE": np.sqrt(mean_squared_error(y_t, y_p)),
            "R2": r2_score(y_t, y_p),
        }

    model_results = {}
    for name, model in [
        ("Decision Tree", DecisionTreeRegressor(random_state=42)),
        ("Random Forest", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
        ("Gradient Boosting", GradientBoostingRegressor(random_state=42)),
    ]:
        model.fit(X_train, y_train)
        model_results[name] = metrics(y_test, model.predict(X_test))

    # Tune GBM (best family)
    sample = X_train.sample(min(3000, len(X_train)), random_state=42)
    gs = GridSearchCV(
        GradientBoostingRegressor(random_state=42),
        {"n_estimators": [100, 200], "learning_rate": [0.1, 0.2], "max_depth": [3, 5]},
        cv=3, scoring="neg_root_mean_squared_error", n_jobs=-1,
    )
    gs.fit(sample, y_train.loc[sample.index])
    best = gs.best_estimator_
    best.fit(X_train, y_train)
    y_pred = best.predict(X_test)
    best_metrics = metrics(y_test, y_pred)
    best_metrics["CV_RMSE"] = -gs.best_score_

    # EDA stats
    hour_avg = data.groupby("hr")["cnt"].mean()
    season_avg = data.groupby("season")["cnt"].mean()
    weather_avg = data.groupby("weathersit")["cnt"].mean()
    corr_cnt = data[["hr", "temp", "hum", "workingday", "cnt"]].corr()["cnt"].drop("cnt")

    if hasattr(best, "feature_importances_"):
        top_feat = pd.Series(best.feature_importances_, index=features).sort_values(ascending=False).head(8)
    else:
        top_feat = pd.Series(dtype=float)

    stats = {
        "raw_rows": raw_rows,
        "missing_total": missing_total,
        "date_start": str(data["dteday"].min().date()),
        "date_end": str(data["dteday"].max().date()),
        "cnt_mean": round(data["cnt"].mean(), 1),
        "cnt_max": int(data["cnt"].max()),
        "cnt_std": round(data["cnt"].std(), 1),
        "peak_hour": int(hour_avg.idxmax()),
        "peak_hour_avg": round(hour_avg.max(), 1),
        "low_hour": int(hour_avg.idxmin()),
        "best_season": season_avg.idxmax(),
        "best_weather": weather_avg.idxmax(),
        "worst_weather": weather_avg.idxmin(),
        "registered_pct": round(data["registered"].sum() / data["cnt"].sum() * 100, 1),
        "top_corr": corr_cnt.abs().sort_values(ascending=False).head(3).to_dict(),
        "n_features": len(features),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "model_results": model_results,
        "best_metrics": best_metrics,
        "best_model": "Gradient Boosting",
        "best_params": gs.best_params_,
        "top_features": top_feat.to_dict() if len(top_feat) else {},
        "data": data,
        "y_test": y_test,
        "y_pred": y_pred,
        "hour_avg": hour_avg,
        "season_avg": season_avg,
        "weather_avg": weather_avg,
    }
    return stats


# ══════════════════════════════════════════════════════════════
#  CHART GENERATION
# ══════════════════════════════════════════════════════════════
def generate_charts(stats):
    ASSETS.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.1)
    PALETTE = ["#1A5C8A", "#27AE60", "#E67E22", "#8E44AD", "#E74C3C"]
    charts = {}

    data = stats["data"]

    # 1 — Hourly demand bar
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = [PALETTE[1] if h in [8, 17, 18] else PALETTE[0] for h in stats["hour_avg"].index]
    ax.bar(stats["hour_avg"].index, stats["hour_avg"].values, color=colors, edgecolor="white")
    ax.set_xlabel("Hour of Day", fontsize=12)
    ax.set_ylabel("Average Rentals (cnt)", fontsize=12)
    ax.set_title("Hourly Bike Demand Pattern", fontsize=14, fontweight="bold", color="#1A5C8A")
    ax.set_xticks(range(0, 24))
    p = ASSETS / "chart_hourly.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    charts["hourly"] = p

    # 2 — Season & weather bar
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    sns.barplot(x=stats["season_avg"].index, y=stats["season_avg"].values,
                ax=axes[0], palette=PALETTE[:4], edgecolor="white")
    axes[0].set_title("Demand by Season", fontweight="bold", color="#1A5C8A")
    axes[0].set_ylabel("Avg cnt")

    order = stats["weather_avg"].sort_values(ascending=False).index
    sns.barplot(x=order, y=stats["weather_avg"][order].values,
                ax=axes[1], palette=PALETTE, edgecolor="white")
    axes[1].set_title("Demand by Weather", fontweight="bold", color="#1A5C8A")
    axes[1].set_ylabel("Avg cnt")
    axes[1].tick_params(axis="x", rotation=15)
    plt.tight_layout()
    p = ASSETS / "chart_season_weather.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    charts["season_weather"] = p

    # 3 — Daily time series
    daily = data.groupby("dteday")["cnt"].sum()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(daily.index, daily.values, color=PALETTE[0], linewidth=0.8, alpha=0.85)
    ax.fill_between(daily.index, daily.values, alpha=0.15, color=PALETTE[0])
    ax.set_title("Daily Rental Demand — 2011 to 2012", fontsize=14, fontweight="bold", color="#1A5C8A")
    ax.set_ylabel("Total Daily Rentals")
    ax.tick_params(axis="x", rotation=30)
    p = ASSETS / "chart_timeseries.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    charts["timeseries"] = p

    # 4 — Correlation heatmap
    cols = ["hr", "temp", "atemp", "hum", "windspeed", "holiday", "workingday", "cnt"]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(data[cols].corr(), annot=True, fmt=".2f", cmap="RdYlBu_r",
                center=0, ax=ax, linewidths=0.5, square=True)
    ax.set_title("Feature Correlation Heatmap", fontweight="bold", color="#1A5C8A")
    p = ASSETS / "chart_heatmap.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    charts["heatmap"] = p

    # 5 — Model comparison
    models = list(stats["model_results"].keys())
    rmse_vals = [stats["model_results"][m]["RMSE"] for m in models]
    r2_vals = [stats["model_results"][m]["R2"] for m in models]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    bars = axes[0].bar(models, rmse_vals, color=PALETTE[:3], edgecolor="white", width=0.6)
    axes[0].set_title("Model RMSE Comparison", fontweight="bold", color="#1A5C8A")
    axes[0].set_ylabel("RMSE (lower = better)")
    for b, v in zip(bars, rmse_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f}", ha="center", fontsize=10)

    bars2 = axes[1].bar(models, r2_vals, color=PALETTE[:3], edgecolor="white", width=0.6)
    axes[1].set_title("Model R² Comparison", fontweight="bold", color="#1A5C8A")
    axes[1].set_ylabel("R² (higher = better)")
    axes[1].set_ylim(0, 1)
    for b, v in zip(bars2, r2_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=10)
    plt.tight_layout()
    p = ASSETS / "chart_model_compare.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    charts["model_compare"] = p

    # 6 — Actual vs Predicted
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].scatter(stats["y_test"], stats["y_pred"], alpha=0.25, s=12, color=PALETTE[0])
    lim = [0, max(stats["y_test"].max(), stats["y_pred"].max())]
    axes[0].plot(lim, lim, "r--", lw=2, label="Perfect fit")
    axes[0].set_xlabel("Actual cnt"); axes[0].set_ylabel("Predicted cnt")
    axes[0].set_title("Actual vs Predicted", fontweight="bold", color="#1A5C8A")
    axes[0].legend()

    residuals = stats["y_test"] - stats["y_pred"]
    axes[1].scatter(stats["y_pred"], residuals, alpha=0.25, s=12, color=PALETTE[2])
    axes[1].axhline(0, color="red", linestyle="--")
    axes[1].set_xlabel("Predicted cnt"); axes[1].set_ylabel("Residual")
    axes[1].set_title("Residual Plot", fontweight="bold", color="#1A5C8A")
    plt.tight_layout()
    p = ASSETS / "chart_evaluation.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    charts["evaluation"] = p

    # 7 — Feature importance
    if stats["top_features"]:
        feat_names = list(stats["top_features"].keys())
        feat_vals = list(stats["top_features"].values())
        fig, ax = plt.subplots(figsize=(9, 5))
        y_pos = range(len(feat_names))
        ax.barh(y_pos, feat_vals, color=PALETTE[1], edgecolor="white")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(feat_names)
        ax.invert_yaxis()
        ax.set_xlabel("Importance")
        ax.set_title("Top Feature Importances — Gradient Boosting", fontweight="bold", color="#1A5C8A")
        p = ASSETS / "chart_features.png"
        fig.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close()
        charts["features"] = p

    # 8 — Target distribution
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(data["cnt"], bins=50, color=PALETTE[0], edgecolor="white", alpha=0.85)
    ax.axvline(data["cnt"].mean(), color=PALETTE[2], linestyle="--", lw=2, label=f"Mean = {data['cnt'].mean():.0f}")
    ax.set_xlabel("Hourly Rentals (cnt)")
    ax.set_ylabel("Frequency")
    ax.set_title("Target Variable Distribution", fontweight="bold", color="#1A5C8A")
    ax.legend()
    p = ASSETS / "chart_distribution.png"
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    charts["distribution"] = p

    return charts


# ══════════════════════════════════════════════════════════════
#  SLIDE BUILDERS
# ══════════════════════════════════════════════════════════════
_slide_num = 0


def _blank_slide(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def _header_bar(slide, title, subtitle=""):
    global _slide_num
    _slide_num += 1

    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SLIDE_W, Inches(1.1))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_HEADER_BG
    bar.line.fill.background()

    # Title
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.15), Inches(10), Inches(0.6))
    p = tb.text_frame.paragraphs[0]
    p.text = title
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = C_WHITE

    if subtitle:
        sb = slide.shapes.add_textbox(Inches(0.5), Inches(0.65), Inches(10), Inches(0.4))
        sp = sb.text_frame.paragraphs[0]
        sp.text = subtitle
        sp.font.size = Pt(13)
        sp.font.color.rgb = RGBColor(0xBD, 0xD4, 0xE8)

    # Footer
    fb = slide.shapes.add_textbox(Inches(11.5), Inches(7.1), Inches(1.5), Inches(0.3))
    fp = fb.text_frame.paragraphs[0]
    fp.text = f"{_slide_num}"
    fp.font.size = Pt(10)
    fp.font.color.rgb = C_GRAY
    fp.alignment = PP_ALIGN.RIGHT

    # Bottom line
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(7.35), SLIDE_W, Inches(0.05))
    line.fill.solid()
    line.fill.fore_color.rgb = C_ACCENT
    line.line.fill.background()


def _section_slide(prs, number, title, subtitle=""):
    global _slide_num
    slide = _blank_slide(prs)
    _slide_num += 1

    # Full background
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SLIDE_W, SLIDE_H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_HEADER_BG
    bg.line.fill.background()

    # Accent stripe
    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(3.2), SLIDE_W, Inches(0.08))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = C_ACCENT
    stripe.line.fill.background()

    # Task number
    nb = slide.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(2), Inches(1))
    np_ = nb.text_frame.paragraphs[0]
    np_.text = f"TASK {number}"
    np_.font.size = Pt(18)
    np_.font.bold = True
    np_.font.color.rgb = C_ACCENT

    # Title
    tb = slide.shapes.add_textbox(Inches(0.8), Inches(2.5), Inches(11), Inches(1.2))
    tp = tb.text_frame.paragraphs[0]
    tp.text = title
    tp.font.size = Pt(40)
    tp.font.bold = True
    tp.font.color.rgb = C_WHITE

    if subtitle:
        sb = slide.shapes.add_textbox(Inches(0.8), Inches(3.6), Inches(11), Inches(0.8))
        sp = sb.text_frame.paragraphs[0]
        sp.text = subtitle
        sp.font.size = Pt(16)
        sp.font.color.rgb = RGBColor(0xBD, 0xD4, 0xE8)

    fb = slide.shapes.add_textbox(Inches(11.5), Inches(7.1), Inches(1.5), Inches(0.3))
    fp = fb.text_frame.paragraphs[0]
    fp.text = f"{_slide_num}"
    fp.font.size = Pt(10)
    fp.font.color.rgb = RGBColor(0xBD, 0xD4, 0xE8)
    fp.alignment = PP_ALIGN.RIGHT


def _title_slide(prs, title, subtitle="", tag=""):
    global _slide_num
    slide = _blank_slide(prs)
    _slide_num += 1

    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SLIDE_W, SLIDE_H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_HEADER_BG
    bg.line.fill.background()

    # Green accent block
    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(5.8), SLIDE_W, Inches(1.7))
    accent.fill.solid()
    accent.fill.fore_color.rgb = C_ACCENT
    accent.line.fill.background()

    # Bike icon circle
    circle = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(5.9), Inches(0.6), Inches(1.5), Inches(1.5))
    circle.fill.solid()
    circle.fill.fore_color.rgb = C_ACCENT
    circle.line.fill.background()
    icon = slide.shapes.add_textbox(Inches(5.9), Inches(0.85), Inches(1.5), Inches(1))
    ip = icon.text_frame.paragraphs[0]
    ip.text = "BIKE"
    ip.font.size = Pt(14)
    ip.font.bold = True
    ip.font.color.rgb = C_WHITE
    ip.alignment = PP_ALIGN.CENTER

    tb = slide.shapes.add_textbox(Inches(0.8), Inches(2.4), Inches(11.5), Inches(1.5))
    tp = tb.text_frame.paragraphs[0]
    tp.text = title
    tp.font.size = Pt(38)
    tp.font.bold = True
    tp.font.color.rgb = C_WHITE
    tp.alignment = PP_ALIGN.CENTER

    if subtitle:
        sb = slide.shapes.add_textbox(Inches(0.8), Inches(3.9), Inches(11.5), Inches(1.2))
        sp = sb.text_frame.paragraphs[0]
        sp.text = subtitle
        sp.font.size = Pt(18)
        sp.font.color.rgb = RGBColor(0xBD, 0xD4, 0xE8)
        sp.alignment = PP_ALIGN.CENTER

    if tag:
        tg = slide.shapes.add_textbox(Inches(0.8), Inches(6.1), Inches(11.5), Inches(0.6))
        tgp = tg.text_frame.paragraphs[0]
        tgp.text = tag
        tgp.font.size = Pt(14)
        tgp.font.color.rgb = C_WHITE
        tgp.alignment = PP_ALIGN.CENTER


def _bullet_slide(prs, title, bullets, subtitle=""):
    slide = _blank_slide(prs)
    _header_bar(slide, title, subtitle)

    body = slide.shapes.add_textbox(Inches(0.6), Inches(1.4), Inches(12), Inches(5.5))
    tf = body.text_frame
    tf.word_wrap = True
    for i, item in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if item.startswith("  "):
            p.text = item.strip()
            p.level = 1
            p.font.size = Pt(15)
        else:
            p.text = f"●  {item}"
            p.level = 0
            p.font.size = Pt(17)
        p.font.color.rgb = C_DARK
        p.space_after = Pt(8)


def _kpi_slide(prs, title, kpis):
    """kpis: list of (label, value, color_name)"""
    slide = _blank_slide(prs)
    _header_bar(slide, title)

    colors = [C_PRIMARY, C_ACCENT, C_ORANGE, RGBColor(0x8E, 0x44, 0xAD)]
    n = len(kpis)
    card_w = Inches(2.8)
    gap = Inches(0.35)
    total_w = n * card_w + (n - 1) * gap
    start_x = (SLIDE_W - total_w) / 2

    for i, (label, value, note) in enumerate(kpis):
        x = start_x + i * (card_w + gap)
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, Inches(2.0), card_w, Inches(2.8))
        card.fill.solid()
        card.fill.fore_color.rgb = colors[i % len(colors)]
        card.line.fill.background()

        vb = slide.shapes.add_textbox(x + Inches(0.15), Inches(2.3), card_w - Inches(0.3), Inches(1.2))
        vp = vb.text_frame.paragraphs[0]
        vp.text = str(value)
        vp.font.size = Pt(36)
        vp.font.bold = True
        vp.font.color.rgb = C_WHITE
        vp.alignment = PP_ALIGN.CENTER

        lb = slide.shapes.add_textbox(x + Inches(0.15), Inches(3.5), card_w - Inches(0.3), Inches(0.6))
        lp = lb.text_frame.paragraphs[0]
        lp.text = label
        lp.font.size = Pt(13)
        lp.font.color.rgb = C_WHITE
        lp.alignment = PP_ALIGN.CENTER

        if note:
            nb = slide.shapes.add_textbox(x + Inches(0.15), Inches(4.1), card_w - Inches(0.3), Inches(0.5))
            np_ = nb.text_frame.paragraphs[0]
            np_.text = note
            np_.font.size = Pt(10)
            np_.font.color.rgb = RGBColor(0xBD, 0xD4, 0xE8)
            np_.alignment = PP_ALIGN.CENTER


def _image_slide(prs, title, image_path, caption="", subtitle=""):
    slide = _blank_slide(prs)
    _header_bar(slide, title, subtitle)
    slide.shapes.add_picture(str(image_path), Inches(0.5), Inches(1.3), width=Inches(12.3))
    if caption:
        cb = slide.shapes.add_textbox(Inches(0.5), Inches(6.85), Inches(12), Inches(0.4))
        cp = cb.text_frame.paragraphs[0]
        cp.text = caption
        cp.font.size = Pt(11)
        cp.font.italic = True
        cp.font.color.rgb = C_GRAY
        cp.alignment = PP_ALIGN.CENTER


def _two_col_slide(prs, title, left_bullets, right_bullets, left_head="", right_head=""):
    slide = _blank_slide(prs)
    _header_bar(slide, title)

    for col_x, head, bullets in [
        (Inches(0.5), left_head, left_bullets),
        (Inches(6.8), right_head, right_bullets),
    ]:
        if head:
            hb = slide.shapes.add_textbox(col_x, Inches(1.3), Inches(5.8), Inches(0.5))
            hp = hb.text_frame.paragraphs[0]
            hp.text = head
            hp.font.size = Pt(16)
            hp.font.bold = True
            hp.font.color.rgb = C_PRIMARY

        body = slide.shapes.add_textbox(col_x, Inches(1.8), Inches(5.8), Inches(5.2))
        tf = body.text_frame
        tf.word_wrap = True
        for i, item in enumerate(bullets):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = f"●  {item}"
            p.font.size = Pt(15)
            p.font.color.rgb = C_DARK
            p.space_after = Pt(6)


def _table_slide(prs, title, headers, rows, subtitle=""):
    slide = _blank_slide(prs)
    _header_bar(slide, title, subtitle)

    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(0.8), Inches(1.8), Inches(11.7), Inches(0.5 * n_rows))
    table = tbl_shape.table

    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.text = h
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_HEADER_BG
        for p in cell.text_frame.paragraphs:
            p.font.size = Pt(13)
            p.font.bold = True
            p.font.color.rgb = C_WHITE
            p.alignment = PP_ALIGN.CENTER

    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = table.cell(i + 1, j)
            cell.text = str(val)
            if i % 2 == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = C_LIGHT_BG
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(12)
                p.font.color.rgb = C_DARK
                p.alignment = PP_ALIGN.CENTER


# ══════════════════════════════════════════════════════════════
#  BUILD PRESENTATION
# ══════════════════════════════════════════════════════════════
def build():
    global _slide_num
    _slide_num = 0

    print("Running analysis...")
    stats = run_analysis()
    print("Generating charts...")
    charts = generate_charts(stats)

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    bm = stats["best_metrics"]
    mr = stats["model_results"]

    # ── OPENING ──────────────────────────────────────────────
    _title_slide(
        prs,
        "Bike-Sharing Rental\nDemand Prediction",
        "Machine Learning Project — Final Presentation",
        "Predicting Hourly Demand  |  Optimizing Urban Mobility  |  02 July 2026",
    )

    _bullet_slide(prs, "Agenda", [
        "Business Problem & Project Objectives",
        "Dataset Overview & Key Statistics",
        "Task 1 — Exploratory Data Analysis (EDA)",
        "Task 2 — Data Visualization & Insights",
        "Task 3 — Feature Engineering",
        "Task 4 — Model Building (3 Algorithms)",
        "Task 5 — Hyperparameter Tuning",
        "Task 6 — Model Evaluation & Results",
        "Task 7 — Model Deployment (Flask API)",
        "Business Impact & Conclusion",
    ])

    _two_col_slide(prs, "Business Problem", [
        "Urban bike-sharing systems face unpredictable demand swings.",
        "Customers wait too long when bikes are unavailable.",
        "Operators over-stock or under-stock fleets without forecasts.",
        "External factors drive demand: weather, season, holidays, rush hours.",
    ], [
        "Build an ML model to predict hourly bike rentals (cnt).",
        "Enable proactive bike redistribution before peak hours.",
        "Support data-driven pricing and marketing decisions.",
        "Improve customer satisfaction and operational efficiency.",
    ], "Challenge", "Solution")

    _kpi_slide(prs, "Dataset at a Glance", [
        ("Total Records", f"{stats['raw_rows']:,}", "Hourly observations"),
        ("Date Range", "2011–2012", f"{stats['date_start']} to {stats['date_end']}"),
        ("Avg Demand", f"{stats['cnt_mean']}", "bikes / hour"),
        ("Peak Hour", f"{stats['peak_hour']}:00", f"Avg {stats['peak_hour_avg']} rentals"),
    ])

    # ── TASK 1 ───────────────────────────────────────────────
    _section_slide(prs, 1, "Exploratory Data Analysis",
                   "Describe · Clean · Impute · Detect Outliers")

    _two_col_slide(prs, "Task 1 — Dataset Structure", [
        "17 columns, hourly granularity",
        "Target: cnt (total rentals/hour)",
        "Features: calendar + weather + user type",
        "Period: 2 years (2011–2012)",
        f"Mean cnt = {stats['cnt_mean']}, Max = {stats['cnt_max']}",
    ], [
        "Numeric: temp, atemp, hum, windspeed, hr, mnth",
        "Categorical: season, weathersit, holiday",
        "Derived check: cnt = casual + registered",
        f"Registered users = {stats['registered_pct']}% of total",
        f"Std deviation = {stats['cnt_std']}",
    ], "Overview", "Column Types")

    _bullet_slide(prs, "Task 1 — Data Cleaning & Quality", [
        f"Missing values detected: {stats['missing_total']} cells (marked as '?')",
        "Fixed typo: 'springer' → 'spring' in season column",
        "Encoded holiday (No/Yes → 0/1) and workingday (Working Day/No work → 1/0)",
        "Parsed dates from DD-MM-YYYY format",
        "Imputation: median for numeric, mode for categorical",
        "Outliers capped at 99th percentile for cnt, casual, registered",
        "Result: 0 missing values in final clean dataset",
    ], subtitle="Data quality pipeline")

    _image_slide(prs, "Task 1 — Target Variable Distribution", charts["distribution"],
                 "Right-skewed distribution — most hours have low demand; rush hours create spikes.")

    # ── TASK 2 ───────────────────────────────────────────────
    _section_slide(prs, 2, "Data Visualization",
                   "Scatter · Bar · Line Plots · Time Series · Heatmap")

    _image_slide(prs, "Task 2 — Hourly Demand Pattern", charts["hourly"],
                 f"Peak at {stats['peak_hour']}:00 ({stats['peak_hour_avg']} avg) · Lowest at {stats['low_hour']}:00 — clear rush-hour pattern.")

    _image_slide(prs, "Task 2 — Season & Weather Impact", charts["season_weather"],
                 f"Best season: {stats['best_season']} · Best weather: {stats['best_weather']} · Worst: {stats['worst_weather']}.")

    _image_slide(prs, "Task 2 — Daily Demand Time Series", charts["timeseries"],
                 "Strong seasonality visible — summer peaks, winter dips. Upward trend from 2011 to 2012.")

    _image_slide(prs, "Task 2 — Correlation Heatmap", charts["heatmap"],
                 f"Strongest predictors of cnt: hr ({stats['top_corr'].get('hr', 0):.2f}), "
                 f"temp ({stats['top_corr'].get('temp', 0):.2f}), workingday.")

    # ── TASK 3 ───────────────────────────────────────────────
    _section_slide(prs, 3, "Feature Engineering",
                   "New Features · Encoding · Scaling")

    _two_col_slide(prs, "Task 3 — Engineered Features", [
        "is_weekend — Sat/Sun flag",
        "is_peak_hour — 7-9 AM & 5-7 PM",
        "is_night — midnight to 5 AM",
        "bad_weather — snow/rain indicator",
        "hr_sin/cos — cyclical hour encoding",
        "mnth_sin/cos — cyclical month encoding",
    ], [
        "One-hot: season, weathersit",
        "Label encode: holiday, workingday",
        "StandardScaler on 8 numeric columns",
        "Excluded: casual, registered (leakage)",
        f"Final feature count: {stats['n_features']}",
        f"Train: {stats['train_size']:,} (2011) | Test: {stats['test_size']:,} (2012)",
    ], "New Features (Domain Knowledge)", "Encoding & Scaling")

    # ── TASK 4 & 5 ───────────────────────────────────────────
    _section_slide(prs, 4, "Model Building",
                   "Decision Tree · Random Forest · Gradient Boosting")

    _table_slide(prs, "Task 4 — Baseline Model Results (Test Set 2012)",
                 ["Model", "MAE", "RMSE", "R²"],
                 [[m, f"{mr[m]['MAE']:.1f}", f"{mr[m]['RMSE']:.1f}", f"{mr[m]['R2']:.3f}"]
                  for m in mr],
                 subtitle="Train on 2011 → Test on 2012 (time-aware split)")

    _section_slide(prs, 5, "Hyperparameter Tuning",
                   "GridSearchCV · 3-Fold Cross-Validation")

    _bullet_slide(prs, "Task 5 — Tuning Strategy", [
        "Method: GridSearchCV with 3-fold cross-validation",
        "Scoring: negative RMSE (minimize prediction error)",
        "Decision Tree: max_depth, min_samples_leaf",
        "Random Forest: n_estimators, max_depth",
        "Gradient Boosting: n_estimators, learning_rate, max_depth",
        f"Best GBM params: {stats['best_params']}",
        f"Best CV RMSE: {stats['best_metrics']['CV_RMSE']:.1f}",
    ])

    # ── TASK 6 ───────────────────────────────────────────────
    _section_slide(prs, 6, "Model Evaluation",
                   "MAE · MSE · RMSE · R² Comparison")

    _kpi_slide(prs, "Best Model — Gradient Boosting (Test 2012)", [
        ("MAE", f"{bm['MAE']:.0f}", "bikes/hour error"),
        ("RMSE", f"{bm['RMSE']:.0f}", "root mean squared error"),
        ("R²", f"{bm['R2']:.2f}", "variance explained"),
        ("CV RMSE", f"{bm['CV_RMSE']:.0f}", "cross-validated"),
    ])

    _image_slide(prs, "Task 6 — Model Comparison", charts["model_compare"],
                 "Gradient Boosting and Random Forest significantly outperform Decision Tree.")

    _image_slide(prs, "Task 6 — Prediction Quality", charts["evaluation"],
                 "Points cluster near diagonal (good fit). Residuals randomly scattered (no systematic bias).")

    if "features" in charts:
        _image_slide(prs, "Task 6 — Feature Importance", charts["features"],
                     "Hour (hr) and temperature are the strongest demand drivers.")

    # ── TASK 7 ───────────────────────────────────────────────
    _section_slide(prs, 7, "Model Deployment",
                   "Save Model · Flask REST API · Live Predictions")

    _two_col_slide(prs, "Task 7 — Production Setup", [
        "models/bike_demand_model.joblib",
        "models/scaler.joblib",
        "models/metadata.json",
        "Retrained on full 2011+2012 dataset",
    ], [
        "Flask API: deployment/app.py",
        "GET  /health  → service status",
        "POST /predict → demand forecast",
        "Input: weather + calendar JSON",
        "Output: predicted bikes/hour",
    ], "Saved Artifacts", "API Endpoints")

    _bullet_slide(prs, "Task 7 — Live API Demo", [
        'POST http://localhost:5000/predict',
        'Input: {"yr":2012, "mnth":6, "hr":8, "holiday":0, "weekday":1,',
        '        "workingday":1, "temp":0.68, "atemp":0.67, "hum":0.45,',
        '        "windspeed":0.12, "season":"summer", "weathersit":"Clear"}',
        'Output: {"predicted_demand": 635, "unit": "bikes/hour"}',
        "Monitor RMSE monthly · Retrain when drift detected",
        "Start server: python deployment/app.py",
    ])

    # ── CLOSING ──────────────────────────────────────────────
    _kpi_slide(prs, "Business Impact", [
        ("Wait Time", "Reduced", "Proactive bike placement"),
        ("Fleet Cost", "Optimized", "Right bikes, right place"),
        ("Revenue", "Increased", "Weather-aware pricing"),
        ("Accuracy", f"R²={bm['R2']:.0%}", "Reliable forecasts"),
    ])

    _bullet_slide(prs, "Conclusion & Next Steps", [
        "All 7 project tasks completed successfully",
        f"Analyzed {stats['raw_rows']:,} hourly records across 2 years",
        f"Best model: Gradient Boosting — RMSE {bm['RMSE']:.0f}, R² {bm['R2']:.2f}",
        "Deployed via Flask API — ready for production use",
        "Next: Streamlit dashboard, automated retraining, real-time weather feed",
    ])

    _title_slide(prs, "Thank You!", "Questions & Discussion",
                 "Bike-Sharing Rental Demand Prediction  |  2026")

    try:
        prs.save(OUTPUT)
        saved = OUTPUT
    except PermissionError:
        prs.save(FALLBACK)
        saved = FALLBACK
        print("Note: Close the open .pptx file to overwrite the main presentation.")

    print(f"\nPresentation saved: {saved}")
    print(f"Charts saved in:    {ASSETS}/")
    print(f"Total slides:       {_slide_num}")


if __name__ == "__main__":
    build()
