import numpy as np

def metadata():
    return {
        "name": "False Position Method",
        "category": "Root Finding",
        "description": "Finds a root by connecting endpoints with a straight line.",
        "inputs": [
            {"name": "f", "label": "f(x)", "type": "expr", "default": "x**2 - 2"},
            {"name": "x_lower", "label": "Lower Bound (xl)", "type": "float", "default": 0.0},
            {"name": "x_upper", "label": "Upper Bound (xu)", "type": "float", "default": 2.0},
            {"name": "tolerance", "label": "Tolerance (%)", "type": "float", "default": 0.001},
            {"name": "max_iterations", "label": "Max Iterations", "type": "int", "default": 50},
        ],
        "plot": True,
        "table": True
    }

def compute(f, x_lower, x_upper, tolerance, max_iterations):
    if f(x_lower) * f(x_upper) >= 0:
        raise ValueError("f(xl) and f(xu) must have opposite signs.")
    
    history = []
    x_root = x_upper
    
    for i in range(max_iterations):
        fl = f(x_lower)
        fu = f(x_upper)
        x_root_new = x_upper - (fu * (x_lower - x_upper)) / (fl - fu)
        fr = f(x_root_new)
        
        error = abs((x_root_new - x_root) / x_root_new) * 100 if i > 0 else 100.0
        
        history.append({
            "Iter": i + 1,
            "xl": f"{x_lower:.6f}",
            "xu": f"{x_upper:.6f}",
            "xr": f"{x_root_new:.6f}",
            "f(xr)": f"{fr:.6e}",
            "Error %": f"{error:.4f}"
        })
        
        if error < tolerance:
            break
            
        if fl * fr < 0:
            x_upper = x_root_new
        else:
            x_lower = x_root_new
        x_root = x_root_new

    x_vals = np.linspace(x_lower - 1, x_upper + 1, 200)
    plot_data = {
        "title": "False Position Convergence",
        "series": [
            {"x": x_vals, "y": [f(x) for x in x_vals], "label": "f(x)", "type": "line"},
            {"x": [x_root], "y": [f(x_root)], "label": "Root", "type": "scatter", "color": "red"}
        ]
    }
    
    return {
        "text": {"Root": f"{x_root:.8f}", "Iterations": len(history)},
        "table": {"headers": ["Iter", "xl", "xu", "xr", "f(xr)", "Error %"], "rows": history},
        "plot": plot_data
    }