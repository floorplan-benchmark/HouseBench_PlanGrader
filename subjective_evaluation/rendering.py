"""Polygon drawing helper for anonymous subjective review renderings."""
from __future__ import annotations

from matplotlib.patches import PathPatch
from matplotlib.path import Path as PlotPath
from shapely.geometry.polygon import orient


def draw_poly(ax, poly, face, alpha: float = 1.0, edge: str = "#343B42", hatch: str | None = None) -> None:
    """Render a Polygon or MultiPolygon (including interior holes) onto a Matplotlib axes."""
    parts = list(poly.geoms) if hasattr(poly, "geoms") else [poly]
    for part in parts:
        if part.is_empty or part.geom_type != "Polygon":
            continue
        part = orient(part, sign=1.0)
        vertices = []
        codes = []
        for ring in [part.exterior, *part.interiors]:
            pts = list(ring.coords)
            vertices.extend(pts)
            codes.extend([PlotPath.MOVETO] + [PlotPath.LINETO] * (len(pts) - 2) + [PlotPath.CLOSEPOLY])
        ax.add_patch(
            PathPatch(
                PlotPath(vertices, codes),
                facecolor=face,
                edgecolor=edge,
                linewidth=1.1,
                alpha=alpha,
                hatch=hatch,
            )
        )
