import numpy as np

def metadata():
    return {
        "name": "Newton's Divided Difference",
        "category": "Interpolation",
        "description": "Calculates an interpolated value using Newton's Divided Difference method.",
        "inputs": [
            {"name": "x_points", "label": "X Data", "type": "list", "default": "[1, 4, 6]"},
            {"name": "y_points", "label": "Y Data", "type": "list", "default": "[0, 1.386294, 1.791759]"},
            {"name": "x_target", "label": "X to Estimate", "type": "float", "default": 2.0},
        ],
        "plot": True,
        "table": True
    }

def compute(x_points, y_points, x_target):
    x = np.array(x_points)
    y = np.array(y_points)
    n = len(x)
    
    if len(x) != len(y):
        raise ValueError("X and Y must have the same number of values.")

    table = np.zeros((n, n))
    table[:, 0] = y
    for j in range(1, n):
        for i in range(n - j):
            table[i][j] = (table[i+1][j-1] - table[i][j-1]) / (x[i+j] - x[i])

    fx_approx = table[0][0]
    poly_str = f"{table[0][0]:.4f}"
    term = 1.0
    
    for i in range(1, n):
        term *= (x_target - x[i-1])
        fx_approx += table[0][i] * term
        
        part = f"({table[0][i]:+.4f})"
        for j in range(i):
            part += f"(x - {x[j]})"
        poly_str += f" {part}"

    history = []
    order_headers = [f"Order {j}" for j in range(1, n)]
    
    for i in range(n):
        row = {"i": i, "x": x[i], "f[x]": y[i]}
        for j in range(1, n):
            header = f"Order {j}"
            if j < n - i:
                row[header] = f"{table[i][j]:.6f}"
            else:
                row[header] = ""
        history.append(row)

    x_range = np.linspace(min(x) - 0.5, max(x) + 0.5, 100)
    y_curve = []
    for xr in x_range:
        val = table[0][0]
        t = 1.0
        for i in range(1, n):
            t *= (xr - x[i-1])
            val += table[0][i] * t
        y_curve.append(val)

    plot_data = {
        "title": "Newton Interpolation",
        "xlabel": "x",
        "ylabel": "f(x)",
        "series": [
            {"x": x_range, "y": y_curve, "label": "Newton Poly", "type": "line", "color": "#3b82f6"},
            {"x": x, "y": y, "label": "Data Points", "type": "scatter", "color": "#ef4444"},
            {"x": [x_target], "y": [fx_approx], "label": f"Result: {fx_approx:.4f}", "type": "scatter", "color": "#10b981"}
        ],
        "legend": True
    }

    return {
        "text": {
            "Estimated Value": f"{fx_approx:.6f}",
            "Polynomial": poly_str,
            "Target X": x_target
        },
        "table": {
            "headers": ["i", "x", "f[x]"] + order_headers,
            "rows": history
        },
        "plot": plot_data
    }