import numpy as np

def metadata():
    return {
        "name": "Fixed Point Iteration",
        "category": "Root Finding",
        "description": "Finds a root by iterating x_{n+1} = g(x_n). Requires |g'(x)| < 1.",
        "inputs": [
            {"name": "g", "label": "g(x) expression", "type": "expr", "default": "sqrt(x + 2)"},
            {"name": "x0", "label": "Initial Guess", "type": "float", "default": 1.0},
            {"name": "tol", "label": "Tolerance", "type": "float", "default": 1e-5},
            {"name": "max_iter", "label": "Max Iterations", "type": "int", "default": 30},
        ],
        "plot": True,
        "table": True
    }

def compute(g, x0, tol, max_iter):
    history = []
    curr_x = x0
    
    cobweb_x = []
    cobweb_y = []
    
    for i in range(max_iter):
        next_x = g(curr_x)
        error = abs(next_x - curr_x)
        
        cobweb_x.extend([curr_x, curr_x])
        cobweb_y.extend([curr_x, next_x])
        
        history.append({
            "Iter": i,
            "x_n": f"{curr_x:.6f}",
            "g(x_n)": f"{next_x:.6f}",
            "Error": f"{error:.6e}"
        })
        
        if error < tol:
            curr_x = next_x
            break
        curr_x = next_x

    cobweb_x.append(curr_x)
    cobweb_y.append(curr_x)

    margin = abs(curr_x - x0) + 1.0
    x_range = np.linspace(min(x0, curr_x) - margin, max(x0, curr_x) + margin, 200)
    
    plot_data = {
        "title": "Fixed Point Cobweb Plot",
        "series": [
            {"x": x_range, "y": [g(x) for x in x_range], "label": "y = g(x)", "type": "line", "color": "#3b82f6"},
            {"x": x_range, "y": x_range, "label": "y = x", "type": "line", "color": "#94a3b8", "style": "--"},
            {"x": cobweb_x, "y": cobweb_y, "label": "Iteration Path", "type": "line", "color": "#ef4444", "width": 1},
            {"x": [curr_x], "y": [curr_x], "label": "Fixed Point", "type": "scatter", "color": "#10b981"}
        ]
    }

    return {
        "text": {
            "Fixed Point": f"{curr_x:.8f}",
            "Iterations": len(history),
            "Status": "Converged" if len(history) < max_iter else "Did not converge"
        },
        "table": {
            "headers": ["Iter", "x_n", "g(x_n)", "Error"],
            "rows": history
        },
        "plot": plot_data
    }