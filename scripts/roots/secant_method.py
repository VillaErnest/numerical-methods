import numpy as np

def metadata():
    return {
        "name": "Secant Method",
        "category": "Root Finding",
        "description": "Root finding using two initial guesses without requiring brackets.",
        "inputs": [
            {"name": "f", "label": "f(x)", "type": "expr", "default": "cos(x) - x"},
            {"name": "x0", "label": "Initial Guess 0", "type": "float", "default": 0.0},
            {"name": "x1", "label": "Initial Guess 1", "type": "float", "default": 1.0},
            {"name": "tol", "label": "Tolerance", "type": "float", "default": 1e-5},
            {"name": "max_iter", "label": "Max Iterations", "type": "int", "default": 20},
        ],
        "plot": True,
        "table": True
    }

def compute(f, x0, x1, tol, max_iter):
    history = []
    for i in range(max_iter):
        f0, f1 = f(x0), f(x1)
        if abs(f1 - f0) < 1e-12: break
        
        x_next = x1 - f1 * (x1 - x0) / (f1 - f0)
        error = abs(x_next - x1)
        
        history.append({"Iter": i+1, "x_n": f"{x_next:.6f}", "f(x_n)": f"{f(x_next):.6e}", "Error": f"{error:.6e}"})
        
        if error < tol: break
        x0, x1 = x1, x_next

    plot_data = {
        "title": "Secant Method",
        "series": [
            {"x": np.linspace(x0-1, x1+1, 100), "y": [f(x) for x in np.linspace(x0-1, x1+1, 100)], "type": "line"},
            {"x": [x1], "y": [f(x1)], "label": "Root", "type": "scatter", "color": "red"}
        ]
    }
    

    return {
        "text": {"Root": f"{x1:.8f}", "Status": "Converged" if len(history) < max_iter else "Max Iter Reached"},
        "table": {"headers": ["Iter", "x_n", "f(x_n)", "Error"], "rows": history},
        "plot": plot_data
    }