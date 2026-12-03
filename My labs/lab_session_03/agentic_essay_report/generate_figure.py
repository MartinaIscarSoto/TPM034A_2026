"""
Generate the two-panel empirical diagnostic figure (figure_empirical.png)
from Lab Session 03 data and model specifications.

Panel A: Bivariate correlation vs. standardized OLS coefficients across the
         16 selected ADE20K semantic classes (highlighting multicollinearity).
Panel B: Spatial audit of MLP test-set prediction residuals (y - y_hat)
         aggregated across Rotterdam H3 hexagons (EPSG:28992).
"""

import os
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore", category=FutureWarning)


def main():
    # Resolve paths relative to agentic_essay_report/ -> lab_session_03/data/
    base_dir = os.path.dirname(os.path.abspath(__file__))
    lab_dir = os.path.dirname(base_dir)
    data_dir = os.path.join(lab_dir, "data")

    meta_path = os.path.join(data_dir, "image_tabular", "image_metadata.csv")
    seg_path = os.path.join(data_dir, "image_tabular", "image_segmentation.csv")
    hex_path = os.path.join(data_dir, "geo", "hexagons.gpkg")

    # 1. Load datasets
    img_metadata = pd.read_csv(meta_path)
    segmentation = pd.read_csv(seg_path)
    hexagons = gpd.read_file(hex_path)

    # Exact 16 outdoor urban ADE20K classes selected in lab_session_03.ipynb
    selected_classes = [
        "tree", "grass", "plant",
        "water", "lake", "river",
        "building", "house", "wall", "fence", "bridge",
        "road", "sidewalk",
        "car",
        "sky",
        "person",
    ]

    seg_selected = segmentation[["img_id"] + selected_classes].copy()
    df = pd.merge(
        img_metadata[["img_id", "hex_id", "attractiveness"]],
        seg_selected,
        on="img_id",
    ).copy()

    # 2. Standardize features and target identically to lab_session_03.ipynb
    scaler = StandardScaler()
    df[selected_classes + ["attractiveness"]] = scaler.fit_transform(
        df[selected_classes + ["attractiveness"]]
    )

    # Compute bivariate correlations across the 16 selected classes
    bivariate_corr = (
        df[selected_classes + ["attractiveness"]]
        .corr()["attractiveness"]
        .drop("attractiveness")
    )

    # Identical 80/20 split (random_state=44)
    X_train, X_test, Y_train, Y_test = train_test_split(
        df[selected_classes],
        df["attractiveness"],
        test_size=0.2,
        random_state=44,
    )

    # 3. Fit OLS baseline (LinearRegression)
    regr = LinearRegression(fit_intercept=True)
    regr.fit(X_train, Y_train)
    ols_pred = regr.predict(X_test)
    ols_r2 = r2_score(Y_test, ols_pred)
    ols_mse = mean_squared_error(Y_test, ols_pred)
    ols_mae = mean_absolute_error(Y_test, ols_pred)

    ols_coefs = pd.Series(regr.coef_, index=selected_classes)

    # 4. Fit optimal MLPRegressor from GridSearchCV in lab_session_03.ipynb
    best_mlp = MLPRegressor(
        activation="relu",
        solver="adam",
        max_iter=1000,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=42,
        alpha=0.01,
        hidden_layer_sizes=(30, 15),
        learning_rate_init=0.001,
    )
    best_mlp.fit(X_train, Y_train)
    mlp_pred = best_mlp.predict(X_test)
    mlp_r2 = r2_score(Y_test, mlp_pred)
    mlp_mse = mean_squared_error(Y_test, mlp_pred)
    mlp_mae = mean_absolute_error(Y_test, mlp_pred)

    # Print exact verified model metrics and coefficient comparison
    print(f"Samples -> Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"OLS -> Test R2: {ols_r2:.4f} | MSE: {ols_mse:.4f} | MAE: {ols_mae:.4f}")
    print(f"MLP -> Test R2: {mlp_r2:.4f} | MSE: {mlp_mse:.4f} | MAE: {mlp_mae:.4f}")

    comp_df = pd.DataFrame({
        "bivariate_corr": bivariate_corr,
        "ols_coef": ols_coefs,
    }).sort_values("ols_coef", ascending=True)
    print("\nFeature comparison (sorted by OLS coef):")
    print(comp_df.round(4).to_string())

    # 5. Compute MLP test-set residuals (y - y_hat) and aggregate per hexagon
    test_res_df = pd.DataFrame({
        "hex_id": df.loc[X_test.index, "hex_id"].values,
        "y_true": Y_test.values,
        "y_pred_mlp": mlp_pred,
        "residual_mlp": Y_test.values - mlp_pred,
    })

    hex_res = (
        test_res_df.groupby("hex_id", as_index=False)
        .agg(
            mean_residual=("residual_mlp", "mean"),
            n_test_imgs=("residual_mlp", "count"),
        )
    )

    hex_proj = hexagons.to_crs(epsg=28992)
    hex_merged = hex_proj.merge(hex_res, on="hex_id", how="inner")

    res_vals = hex_merged["mean_residual"]
    print(
        f"\nTest hexagons covered: {len(hex_merged)} / {len(hex_proj)} "
        f"(mean test imgs/hex: {hex_merged['n_test_imgs'].mean():.2f})"
    )
    print(
        f"Hexagon mean residual summary -> min: {res_vals.min():.3f}, "
        f"p02: {res_vals.quantile(0.02):.3f}, median: {res_vals.median():.3f}, "
        f"p98: {res_vals.quantile(0.98):.3f}, max: {res_vals.max():.3f}, "
        f"std: {res_vals.std():.3f}"
    )

    # Symmetric color limit at 98th absolute percentile so outliers do not wash out contrast
    vlim = float(np.ceil(np.quantile(np.abs(res_vals), 0.98) * 10) / 10.0)
    vlim = max(vlim, 1.0)

    # 6. Build two-panel publication-grade figure (300 DPI)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.labelsize": 9.5,
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2,
        figsize=(13.5, 6.2),
        gridspec_kw={"width_ratios": [1.0, 1.25], "wspace": 0.18},
        dpi=300,
    )

    # --- Panel A: Bivariate Correlation vs. Standardized OLS Coefficients ---
    y_pos = np.arange(len(comp_df))
    bar_h = 0.36

    ax1.barh(
        y_pos + bar_h / 2,
        comp_df["bivariate_corr"],
        height=bar_h,
        color="#7b9bb8",
        alpha=0.9,
        label="Bivariate Correlation ($r$)",
        edgecolor="none",
    )
    ax1.barh(
        y_pos - bar_h / 2,
        comp_df["ols_coef"],
        height=bar_h,
        color="#d95f02",
        alpha=0.92,
        label=f"OLS Coef. ($\\beta$, $R^2$={ols_r2:.3f})",
        edgecolor="none",
    )

    ax1.axvline(0, color="#333333", linewidth=0.9, linestyle="-")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(comp_df.index, fontsize=9)
    ax1.set_xlim(-0.62, 0.68)
    ax1.set_xlabel("Standardized Association with Attractiveness (SD units)")
    ax1.set_title(
        "A. Linear Interpretability: Correlation vs. OLS Weight",
        fontweight="bold",
        loc="left",
        pad=10,
    )
    ax1.grid(axis="x", linestyle=":", alpha=0.5, color="#888888")
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Annotate the key multicollinearity sign flip ('building') and 'sky' shift
    bldg_idx = list(comp_df.index).index("building")
    ax1.annotate(
        f"Suppression flip:\n$r$={comp_df.loc['building', 'bivariate_corr']:+.3f} → $\\beta$={comp_df.loc['building', 'ols_coef']:+.3f}",
        xy=(comp_df.loc["building", "bivariate_corr"], bldg_idx + bar_h / 2),
        xytext=(-0.59, bldg_idx - 2.3),
        fontsize=8,
        fontweight="bold",
        color="#8c2d04",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff7ec", ec="#d95f02", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#8c2d04", lw=0.9, connectionstyle="arc3,rad=-0.15"),
    )

    ax1.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=8.2,
    )

    # --- Panel B: Spatial Choropleth of MLP Test Residuals across Rotterdam ---
    # Plot full Rotterdam hexagon grid as clean muted background
    hex_proj.plot(ax=ax2, color="#e6e6e6", edgecolor="none")

    norm = mcolors.TwoSlopeNorm(vmin=-vlim, vcenter=0.0, vmax=vlim)
    hex_merged.plot(
        column="mean_residual",
        cmap="coolwarm",
        norm=norm,
        ax=ax2,
        edgecolor="face",
        linewidth=0.15,
        legend=True,
        legend_kwds={
            "label": "Mean MLP Test Residual ($y - \\hat{y}_{\\mathrm{MLP}}$, SD units)",
            "orientation": "horizontal",
            "shrink": 0.78,
            "pad": 0.03,
            "aspect": 32,
            "extend": "both",
        },
    )

    ax2.set_title(
        f"B. Spatial Audit: MLP Test Residuals ($R^2$={mlp_r2:.3f}, Unexplained ≈{(1 - mlp_r2)*100:.1f}%)",
        fontweight="bold",
        loc="left",
        pad=10,
    )
    ax2.set_axis_off()

    # Place legend note in upper-left whitespace where no Rotterdam hexagons sit
    ax2.text(
        0.01, 0.97,
        "Blue ($y - \\hat{y} < 0$): MLP over-predicts\nRed ($y - \\hat{y} > 0$): MLP under-predicts\nGrey: No test images",
        transform=ax2.transAxes,
        fontsize=8,
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#bbbbbb", alpha=0.94),
    )

    fig.suptitle(
        "Model Transparency vs. Spatial Blind Spots in Rotterdam Street-View Attractiveness (n = 20,289 Test Images)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )

    output_path = os.path.join(base_dir, "figure_empirical.png")
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved publication figure to: {output_path}")


if __name__ == "__main__":
    main()
