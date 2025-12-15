import numpy as np
import scipy.optimize as opt

def metadata():
    return {
        "name": "Brent's Method",
        "category": "Root Finding",
        "description": "A robust hybrid method combining bisection, secant, and inverse quadratic interpolation.",
        "inputs": [
            {"name": "f", "label": "f(x)", "type": "expr", "default": "x**3 - 0.165*x**2 + 3.993e-4"},
            {"name": "a", "label": "Interval Start (a)", "type": "float", "default": 0.0},
            {"name": "b", "label": "Interval End (b)", "type": "float", "default": 0.11},
            {"name": "tol", "label": "Tolerance", "type": "float", "default": 1e-6},
        ],
        "plot": True,
        "table": False
    }

def compute(f, a, b, tol):
    if f(a) * f(b) > 0:
        raise ValueError("f(a) and f(b) must have opposite signs for Brent's Method.")

    root, result = opt.brentq(f, a, b, xtol=tol, full_output=True)
    
    x_range = np.linspace(a, b, 200)
    y_range = [f(x) for x in x_range]
    
    plot_data = {
        "title": f"Brent's Method Convergence on [{a}, {b}]",
        "series": [
            {"x": x_range, "y": y_range, "label": "f(x)", "type": "line", "color": "#3b82f6"},
            {"x": [a, b], "y": [f(a), f(b)], "label": "Initial Brackets", "type": "scatter", "color": "#64748b"},
            {"x": [root], "y": [f(root)], "label": f"Root ≈ {root:.6f}", "type": "scatter", "color": "#ef4444"},
            {"x": x_range, "y": [0]*len(x_range), "label": "y=0", "type": "line", "color": "black", "style": "--"}
        ]
    }

    return {
        "text": {
            "Found Root": f"{root:.10f}",
            "f(root)": f"{f(root):.2e}",
            "Iterations": result.iterations,
            "Function Calls": result.function_calls,
            "Converged": str(result.converged)
        },
        "plot": plot_data
    }