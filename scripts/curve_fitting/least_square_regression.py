import numpy as np

def metadata():
    return {
        "name": "Least Squares Regression",
        "category": "Curve Fitting",
        "description": "Calculates 1st, 2nd, 3rd, or 4th order polynomial regression.",
        "inputs": [
            {"name": "x_data", "label": "X Data", "type": "list", "default": [1, 2, 3, 4, 5, 6, 7]},
            {"name": "y_data", "label": "Y Data", "type": "list", "default": [0.5, 2.5, 2.0, 4.0, 3.5, 6.0, 5.5]},
            {
                "name": "order", 
                "label": "Polynomial Order", 
                "type": "choice", 
                "choices": ["1st Order", "2nd Order", "3rd Order", "4th Order"], 
                "default": "4th Order"
            },
        ],
        "outputs": ["Equation", "R²", "Coefficients"],
        "plot": True,
        "table": True
    }

def compute(x_data, y_data, order):
    x = np.array(x_data, dtype=float)
    y = np.array(y_data, dtype=float)
    nx = len(x)

    if nx != len(y):
        raise ValueError("X and Y must have the same number of points.")

    if order == "1st Order":
        A = np.column_stack((np.ones(nx), x))
        coeffs = np.linalg.solve(A.T @ A, A.T @ y)
        equation = f"y = {coeffs[0]:.4f} + {coeffs[1]:.4f}x"
        y_pred = coeffs[0] + coeffs[1] * x
        
    elif order == "2nd Order":
        A = np.array([
            [nx, np.sum(x), np.sum(x**2)],
            [np.sum(x), np.sum(x**2), np.sum(x**3)],
            [np.sum(x**2), np.sum(x**3), np.sum(x**4)]
        ])
        B = np.array([np.sum(y), np.sum(x*y), np.sum(x**2*y)])
        coeffs = np.linalg.solve(A, B)
        equation = f"y = {coeffs[0]:.4f} + {coeffs[1]:.4f}x + {coeffs[2]:.4f}x²"
        y_pred = coeffs[0] + coeffs[1]*x + coeffs[2]*x**2

    elif order == "3rd Order":
        x2, x3, x4, x5, x6 = x**2, x**3, x**4, x**5, x**6
        A = np.array([
            [nx, np.sum(x), np.sum(x2), np.sum(x3)],
            [np.sum(x), np.sum(x2), np.sum(x3), np.sum(x4)],
            [np.sum(x2), np.sum(x3), np.sum(x4), np.sum(x5)],
            [np.sum(x3), np.sum(x4), np.sum(x5), np.sum(x6)]
        ])
        B = np.array([np.sum(y), np.sum(x*y), np.sum(x2*y), np.sum(x3*y)])
        coeffs = np.linalg.solve(A, B)
        equation = f"y = {coeffs[0]:.4f} + {coeffs[1]:.4f}x + {coeffs[2]:.4f}x² + {coeffs[3]:.4f}x³"
        y_pred = coeffs[0] + coeffs[1]*x + coeffs[2]*x**2 + coeffs[3]*x**3

    elif order == "4th Order":
        x2, x3, x4, x5, x6, x7, x8 = x**2, x**3, x**4, x**5, x**6, x**7, x**8
        A = np.array([
            [nx, np.sum(x), np.sum(x2), np.sum(x3), np.sum(x4)],
            [np.sum(x), np.sum(x2), np.sum(x3), np.sum(x4), np.sum(x5)],
            [np.sum(x2), np.sum(x3), np.sum(x4), np.sum(x5), np.sum(x6)],
            [np.sum(x3), np.sum(x4), np.sum(x5), np.sum(x6), np.sum(x7)],
            [np.sum(x4), np.sum(x5), np.sum(x6), np.sum(x7), np.sum(x8)]
        ])
        B = np.array([np.sum(y), np.sum(x*y), np.sum(x2*y), np.sum(x3*y), np.sum(x4*y)])
        coeffs = np.linalg.solve(A, B)
        equation = f"y = {coeffs[0]:.4f} + {coeffs[1]:.4f}x + {coeffs[2]:.4f}x² + {coeffs[3]:.4f}x³ + {coeffs[4]:.4f}x⁴"
        y_pred = coeffs[0] + coeffs[1]*x + coeffs[2]*x**2 + coeffs[3]*x**3 + coeffs[4]*x**4

    ss_tot = np.sum((y - np.mean(y))**2)
    ss_res = np.sum((y - y_pred)**2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

    x_fine = np.linspace(min(x), max(x), 100)
    y_fine = np.polyval(coeffs[::-1], x_fine)

    history = [{"Point": i+1, "X": x[i], "Y": y[i], "Predicted": f"{y_pred[i]:.4f}", "Residual": f"{y[i]-y_pred[i]:.4f}"} for i in range(nx)]

    return {
        "text": {
            "Equation": equation,
            "R² Score": f"{r2:.6f}",
            "Coefficients": ", ".join([f"a{i}: {c:.4f}" for i, c in enumerate(coeffs)])
        },
        "plot": {
            "title": f"Least Square Regression - {order}",
            "series": [
                {"x": x, "y": y, "label": "Original Data", "type": "scatter", "color": "#3b82f6"},
                {"x": x_fine, "y": y_fine, "label": "Regression Line", "type": "line", "color": "#ef4444"}
            ]
        },
        "table": {"headers": ["Point", "X", "Y", "Predicted", "Residual"], "rows": history}
    }