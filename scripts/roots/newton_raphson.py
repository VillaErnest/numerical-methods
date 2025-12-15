import numpy as np

def metadata():
    return {
        "name": "Newton-Raphson Method",
        "category": "Root Finding",
        "description": "Finds a root of f(x)=0 using Newton-Raphson iteration with tangent line visualization.",
        "inputs": [
            {"name": "f", "label": "f(x)", "type": "expr", "default": "x**3 - x - 2"},
            {"name": "x0", "label": "Initial guess (x₀)", "type": "float", "default": 1.5},
            {"name": "tol", "label": "Tolerance", "type": "float", "default": 1e-6},
            {"name": "max_iter", "label": "Max Iterations", "type": "int", "default": 50},
        ],
        "outputs": ["Root", "Iterations", "Converged"],
        "plot": True,
        "animation": True,
        "table": True
    }


def compute(f, x0, tol, max_iter):
    history = []
    animation_frames = []
    x = x0
    h = 1e-6
    converged = False

    for i in range(1, max_iter + 1):
        fx = f(x)
        dfx = (f(x + h) - f(x - h)) / (2 * h)
        
        if abs(dfx) < 1e-12:
            raise ValueError(f"Derivative zero at iteration {i}")

        x_new = x - fx / dfx
        dx = abs(x_new - x)

        history.append({
            "Iter": i,
            "x": f"{x:.8f}",
            "f(x)": f"{fx:.8e}",
            "f'(x)": f"{dfx:.8e}",
            "x_new": f"{x_new:.8f}",
            "|dx|": f"{dx:.2e}",
        })
        
        t_range = 3
        t = np.linspace(x - t_range, x + t_range, 100)
        tangent_y = fx + dfx * (t - x)
        
        animation_frames.append({
            'lines': [
                {
                    'x': t,
                    'y': tangent_y,
                    'color': '#f97316',
                    'linewidth': 2.5,
                    'linestyle': '--',
                    'label': 'Tangent Line',
                    'alpha': 0.9
                }
            ],
            'points': [
                {
                    'x': [x],
                    'y': [fx],
                    'color': '#f97316',
                    'size': 250,
                    'zorder': 10,
                    'edgecolor': 'white',
                    'edgewidth': 2.5,
                    'label': f'x_{i} = {x:.4f}'
                },
                {
                    'x': [x_new],
                    'y': [0],
                    'color': '#10b981',
                    'size': 150,
                    'zorder': 9,
                    'edgecolor': 'white',
                    'edgewidth': 2,
                    'label': f'x_{i+1} = {x_new:.4f}'
                }
            ],
            'info_text': f'Iteration {i}/{max_iter}\nx = {x:.6f}\nf(x) = {fx:.6f}\nNext: x = {x_new:.6f}'
        })

        if dx < tol:
            x = x_new
            converged = True
            break
            
        x = x_new
    
    all_x = [float(h["x"]) for h in history] + [x0]
    x_min = min(all_x) - 2
    x_max = max(all_x) + 2
    
    xs = np.linspace(x_min, x_max, 500)
    ys = np.array([f(xi) for xi in xs])
    
    plot_data = {
        "title": "Newton-Raphson Method - Root Finding Visualization",
        "xlabel": "x",
        "ylabel": "f(x)",
        "series": [
            {
                "x": xs, 
                "y": ys, 
                "label": "f(x)", 
                "color": "#3b82f6", 
                "type": "line"
            },
            {
                "x": xs,
                "y": np.zeros_like(xs),
                "label": "y = 0",
                "color": "#94a3b8",
                "type": "line"
            },
            {
                "x": np.array([x]), 
                "y": np.array([f(x)]), 
                "label": f"Root ≈ {x:.6f}", 
                "color": "#10b981", 
                "type": "scatter"
            }
        ],
        "legend": True
    }
    
    text_output = {
        "Root": f"{x:.8f}",
        "f(Root)": f"{f(x):.2e}",
        "Iterations": len(history),
        "Converged": "Yes" if converged else "No",
    }
    
    table_output = {
        "headers": ["Iter", "x", "f(x)", "f'(x)", "x_new", "|dx|"],
        "rows": history
    }
    
    return {
        "text": text_output,
        "plot": plot_data,
        "table": table_output,
        "animation_available": True,
        "animation_frames": animation_frames,
        "animation_config": {
            "interval": 500, 
            "repeat": True
        }
    }