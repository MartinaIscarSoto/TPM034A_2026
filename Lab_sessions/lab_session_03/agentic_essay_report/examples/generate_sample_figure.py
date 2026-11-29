"""
Sample Python script for generating an empirical figure from Lab 03 data.
Students can adapt this script (or work with the Figure Coder agent)
to produce their own custom visualization for their scientific essay.
"""

import os
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

def generate_spatial_attractiveness_map():
    # Relative paths to Lab 03 datasets
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    lab_dir = os.path.dirname(base_dir)
    metadata_path = os.path.join(lab_dir, "data", "image_tabular", "image_metadata.csv")
    hexagons_path = os.path.join(lab_dir, "data", "geo", "hexagons.gpkg")

    print(f"Loading metadata from: {metadata_path}")
    df_meta = pd.read_csv(metadata_path)

    print(f"Loading hexagons from: {hexagons_path}")
    gdf_hex = gpd.read_file(hexagons_path)

    # 1. Compute mean perceived attractiveness per hexagon
    hex_scores = df_meta.groupby("hex_id")["attractiveness"].mean().reset_index()

    # 2. Merge with spatial hexagons
    gdf_merged = gdf_hex.merge(hex_scores, on="hex_id", how="inner")

    # 3. Create high-resolution publication plot
    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)
    gdf_merged.plot(
        column="attractiveness",
        cmap="coolwarm",
        legend=True,
        ax=ax,
        legend_kwds={
            "label": "Mean Perceived Attractiveness (Standardized Score)",
            "orientation": "horizontal",
            "shrink": 0.7,
            "pad": 0.05
        },
        edgecolor="black",
        linewidth=0.2
    )

    ax.set_title("Geospatial Distribution of Perceived Attractiveness in Rotterdam", fontsize=13, weight="bold", pad=12)
    ax.set_axis_off()

    # 4. Save figure
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figure_empirical_example.png")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Empirical figure saved successfully to: {output_path}")

if __name__ == "__main__":
    generate_spatial_attractiveness_map()
