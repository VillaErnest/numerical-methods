import numpy as np
from scipy.interpolate import lagrange

def metadata():
    return {
        "name": "Lagrange Interpolation",
        "category": "Interpolation",
        "description": "Performs Lagrange interpolation on a set of data points.",
        "inputs": [
            {"name": "x_points", "label": "X Data", "type": "list", "default": "[0, 1, 2, 3, 4]"},
            {"name": "y_points", "label": "Y Data", "type": "list", "default": "[1, 3, 2, 5, 4]"},
            {"name": "x_val", "label": "X to evaluate", "type": "float", "default": 2.5},
        ],
        "plot": True,
        "table": True
    }

def compute(x_points, y_points, x_val):
    x_pts = np.array(x_points)
    y_pts = np.array(y_points)
    
    poly = lagrange(x_pts, y_pts)
    y_val = float(poly(x_val))
    
    coeffs = poly.coef
    terms = []
    for i, coef in enumerate(coeffs):
        deg = len(coeffs) - 1 - i
        if abs(coef) > 1e-10:
            if deg == 0: terms.append(f"{coef:.4f}")
            elif deg == 1: terms.append(f"{coef:.4f}x")
            else: terms.append(f"{coef:.4f}x^{deg}")
    poly_str = " + ".join(terms).replace("+ -", "- ")

    x_range = np.linspace(min(x_pts) - 1, max(x_pts) + 1, 100)
    y_range = poly(x_range)
    
    plot_data = {
        "title": "Lagrange Interpolation Curve",
        "series": [
            {"x": x_range, "y": y_range, "label": "Interpolated Polynomial", "type": "line", "color": "#3b82f6"},
            {"x": x_pts, "y": y_pts, "label": "Data Points", "type": "scatter", "color": "#ef4444"},
            {"x": [x_val], "y": [y_val], "label": f"Result at {x_val}", "type": "scatter", "color": "#10b981"}
        ],
        "legend": True
    }

    return {
        "text": {
            "Interpolated Value": f"{y_val:.8f}",
            "Polynomial": poly_str,
            "Degree": len(x_pts) - 1
        },
        "plot": plot_data
    }