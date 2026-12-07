"""Static Pennsylvania county maps for report figures (matplotlib, no GIS deps).

Polygons come from ``data/processed/pa_counties.geojson``
(``python -m src.data.download_geo``). The Streamlit app draws its interactive
maps from the same file with Plotly.
"""

import json
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PatchCollection
from matplotlib.patches import Patch, Polygon

from src.data.download_geo import BOUNDARIES_FILE

# Shrink longitude so the map is not stretched at PA's latitude (~41 N).
_ASPECT = 1 / np.cos(np.radians(41))


@cache
def load_boundaries() -> dict:
    return json.loads(BOUNDARIES_FILE.read_text())


def _rings(geom: dict):
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    for poly in polys:
        yield np.asarray(poly[0])  # outer ring; PA counties have no holes that matter here


def plot_county_map(colors: pd.Series, ax=None, labels: pd.Series | None = None,
                    legend: dict[str, str] | None = None, title: str | None = None,
                    edgecolor: str = "white", label_size: float = 5.5):
    """Fill each county with ``colors[fips]`` (any matplotlib color).

    ``labels`` (optional, indexed by fips) is written at each county's
    centroid. ``legend`` maps legend text -> color.
    """
    ax = ax or plt.gca()
    patches, fills = [], []
    for feat in load_boundaries()["features"]:
        fips = feat["id"]
        for ring in _rings(feat["geometry"]):
            patches.append(Polygon(ring, closed=True))
            fills.append(colors.get(fips, "#dddddd"))
        if labels is not None and fips in labels.index:
            ring = max(_rings(feat["geometry"]), key=len)
            ax.annotate(labels[fips], ring.mean(axis=0), ha="center", va="center", fontsize=label_size)
    ax.add_collection(PatchCollection(patches, facecolor=fills, edgecolor=edgecolor, linewidth=0.6))
    ax.autoscale_view()
    ax.set_aspect(_ASPECT)
    ax.set_axis_off()
    if legend:
        ax.legend(handles=[Patch(facecolor=c, label=t) for t, c in legend.items()],
                  loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(legend),
                  fontsize=8, frameon=False)
    if title:
        ax.set_title(title)
    return ax
