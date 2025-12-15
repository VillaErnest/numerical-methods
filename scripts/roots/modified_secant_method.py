import numpy as np

def metadata():
    return {
        "name": "Modified Secant Method",
        "category": "Root Finding",
        "description": "Root finding using a single initial guess and a perturbation fraction (delta).",
        "inputs": [
            {"name": "f", "label": "f(x)", "type": "expr", "default": "exp(-x) - x"},
            {"name": "x0", "label": "Initial Guess (x0)", "type": "float", "default": 0.5},
            {"name": "delta", "label": "Perturbation (δ)", "type": "float", "default": 0.01},
            {"name": "tol", "label": "Tolerance", "type": "float", "default": 1e-6},
            {"name": "max_iter", "label": "Max Iterations", "type": "int", "default": 20},
        ],
        "plot": True,
        "table": True
    }

def compute(f, x0, delta, tol, max_iter):
    history = []
    x_curr = x0
    
    for i in range(max_iter):
        fx = f(x_curr)
        x_delta = x_curr + (delta * x_curr)
        fx_delta = f(x_delta)
        
        denominator = fx_delta - fx
        if abs(denominator) < 1e-12:
            break
            
        x_next = x_curr - (fx * delta * x_curr) / denominator
        error = abs(x_next - x_curr)
        
        history.append({
            "Iter": i + 1, 
            "x_n": f"{x_curr:.6f}", 
            "f(x_n)": f"{fx:.6e}", 
            "Error": f"{error:.6e}"
        })
        
        if error < tol:
            x_curr = x_next
            break
        x_curr = x_next

    x_start = x0 if x0 < x_curr else x_curr
    x_end = x_curr if x0 < x_curr else x0
    padding = abs(x_end - x_start) * 0.5 + 0.5
    
    plot_x = np.linspace(x_start - padding, x_end + padding, 100)
    
    plot_data = {
        "title": "Modified Secant Convergence",
        "series": [
            {
                "x": plot_x, 
                "y": [f(x) for x in plot_x], 
                "label": "f(x)", 
                "type": "line",
                "color": "#3b82f6"
            },
            {
                "x": [x_curr], 
                "y": [f(x_curr)], 
                "label": f"Root ≈ {x_curr:.4f}", 
                "type": "scatter", 
                "color": "#ef4444"
            },
            {
                "x": plot_x,
                "y": [0 for _ in plot_x],
                "label": "y=0",
                "type": "line",
                "color": "#000000",
                "style": "--"
            }
        ]
    }

    return {
        "text": {
            "Root": f"{x_curr:.8f}", 
            "f(Root)": f"{f(x_curr):.2e}",
            "Status": "Converged" if len(history) < max_iter else "Max Iter Reached"
        },
        "table": {
            "headers": ["Iter", "x_n", "f(x_n)", "Error"], 
            "rows": history
        },
        "plot": plot_data
    }