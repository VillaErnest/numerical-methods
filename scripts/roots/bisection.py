import numpy as np

def metadata():
    return {
        "name": "Bisection Method",
        "category": "Root Finding",
        "description": "Finds a root using the bisection method with interval visualization.",
        "inputs": [
            {"name": "f", "label": "f(x)", "type": "expr", "default": "x**3 - x - 2"},
            {"name": "a", "label": "Left endpoint (a)", "type": "float", "default": 1.0},
            {"name": "b", "label": "Right endpoint (b)", "type": "float", "default": 2.0},
            {"name": "tol", "label": "Tolerance", "type": "float", "default": 1e-6},
            {"name": "max_iter", "label": "Max Iterations", "type": "int", "default": 50},
        ],
        "outputs": ["Root", "Iterations", "Converged"],
        "plot": True,
        "animation": True,
        "table": True
    }


def compute(f, a, b, tol, max_iter):
    fa = f(a)
    fb = f(b)
    
    if fa * fb > 0:
        raise ValueError("f(a) and f(b) must have opposite signs")
    
    history = []
    animation_frames = []
    
    for i in range(1, max_iter + 1):
        c = (a + b) / 2
        fc = f(c)
        
        history.append({
            "Iter": i,
            "a": f"{a:.8f}",
            "b": f"{b:.8f}",
            "c": f"{c:.8f}",
            "f(c)": f"{fc:.8e}",
            "|b-a|": f"{abs(b-a):.2e}"
        })
        
        animation_frames.append({
            'a': a,
            'b': b,
            'c': c,
            'fa': f(a),
            'fb': f(b),
            'fc': fc,
            'iter': i
        })
        
        if abs(fc) < tol or abs(b - a) < tol:
            converged = True
            break
        
        if f(a) * fc < 0:
            b = c
        else:
            a = c
    else:
        converged = False
    
    root = (a + b) / 2
    
    x_range = max(abs(a), abs(b)) + 2
    xs = np.linspace(-x_range, x_range, 500)
    ys = np.array([f(xi) for xi in xs])
    
    plot_data = {
        "title": "Bisection Method - Interval Narrowing",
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
                "x": np.array([root]),
                "y": np.array([f(root)]),
                "label": f"Root ≈ {root:.6f}",
                "color": "#10b981",
                "type": "scatter"
            }
        ],
        "legend": True
    }
    
    text_output = {
        "Root": f"{root:.8f}",
        "f(Root)": f"{f(root):.2e}",
        "Iterations": len(history),
        "Converged": "Yes" if converged else "No",
        "Final Interval": f"[{a:.6f}, {b:.6f}]"
    }
    
    table_output = {
        "headers": ["Iter", "a", "b", "c", "f(c)", "|b-a|"],
        "rows": history
    }
    
    def update_animation(ax, frame, plot_meta, frame_num, total_frames):
        ax.clear()

        for series in plot_meta['series']:
            if series['label'] == 'f(x)':
                ax.plot(series['x'], series['y'],
                       color=series['color'], linewidth=2, alpha=0.4)
            elif series['label'] == 'y = 0':
                ax.plot(series['x'], series['y'],
                       color=series['color'], linewidth=1.5, alpha=0.5)
        
        y_min, y_max = ax.get_ylim()
        ax.axvspan(frame['a'], frame['b'], alpha=0.2, color='yellow',
                  label=f"Interval [{frame['a']:.4f}, {frame['b']:.4f}]")
        
        ax.axvline(frame['a'], color='red', linestyle='--', linewidth=2, alpha=0.6)
        ax.axvline(frame['b'], color='red', linestyle='--', linewidth=2, alpha=0.6)
        
        ax.scatter([frame['a'], frame['b'], frame['c']], 
                  [frame['fa'], frame['fb'], frame['fc']],
                  s=[150, 150, 250], 
                  c=['red', 'red', 'orange'],
                  zorder=10, edgecolors='white', linewidths=2,
                  label='a, b, c')
        
        ax.plot([frame['c'], frame['c']], [0, frame['fc']],
               'g--', linewidth=2, alpha=0.7, label='Midpoint c')
        
        info = f"Iteration {frame['iter']}/{total_frames}\n"
        info += f"a = {frame['a']:.6f}\n"
        info += f"b = {frame['b']:.6f}\n"
        info += f"c = {frame['c']:.6f}\n"
        info += f"f(c) = {frame['fc']:.6f}\n"
        info += f"Interval width: {abs(frame['b'] - frame['a']):.6f}"
        
        ax.text(0.02, 0.98, info, transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='#cbd5e1'),
                fontsize=9, family='monospace')

        
        ax.set_xlabel(plot_meta['xlabel'], fontsize=10, fontweight='bold')
        ax.set_ylabel(plot_meta['ylabel'], fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(frameon=True, fancybox=True, shadow=True, fontsize=9, loc='upper right')
    
    return {
        "text": text_output,
        "plot": plot_data,
        "table": table_output,
        "animation_available": True,
        "animation_frames": animation_frames,
        "animation_update": update_animation,
        "animation_config": {
            "interval": 500,
            "repeat": True
        }
    }
