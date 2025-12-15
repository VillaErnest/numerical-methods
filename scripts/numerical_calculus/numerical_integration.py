import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr, standard_transformations, implicit_multiplication_application
)

def metadata():
    return {
        "name": "Numerical Integration",
        "category": "Integration",
        "description": "Approximates definite integrals using Trapezoidal, Simpson 1/3, and Simpson 3/8 rules.",
        "inputs": [
            {"name": "f", "label": "f(x)", "type": "string", "default": "sin(x)"},
            {"name": "a", "label": "Lower limit a", "type": "float", "default": 0.0},
            {"name": "b", "label": "Upper limit b", "type": "float", "default": 3.14159},
            {"name": "n", "label": "Subintervals n", "type": "int", "default": 12},
            {
                "name": "method",
                "label": "Method",
                "type": "choice",
                "choices": ["Trapezoidal", "Simpson 1/3", "Simpson 3/8"],
                "default": "Trapezoidal"
            }
        ],
        "plot": True,
        "table": True,
        "animation": True
    }


def _parse_function(expr_str):
    x = sp.symbols("x")
    expr = parse_expr(
        expr_str.replace("^", "**"),
        transformations=standard_transformations
        + (implicit_multiplication_application,)
    )
    f_num = sp.lambdify(x, expr, modules="numpy")
    return expr, f_num


def _integrate(f, x, y, h, method):
    if method == "Trapezoidal":
        return h * (0.5 * y[0] + np.sum(y[1:-1]) + 0.5 * y[-1])

    if method == "Simpson 1/3":
        return (
            h / 3
            * (y[0] + y[-1]
               + 4 * np.sum(y[1:-1:2])
               + 2 * np.sum(y[2:-2:2]))
        )
    
    if method == "Simpson 3/8":
        res = y[0] + y[-1]
        for i in range(1, len(y) - 1):
            if i % 3 == 0:
                res += 2 * y[i]
            else:
                res += 3 * y[i]
        return (3 * h / 8) * res

    return np.nan


def compute(f, a, b, n, method):
    expr, f_num = _parse_function(f)

    if a >= b:
        raise ValueError("a must be less than b")

    if method == "Simpson 1/3" and n % 2 != 0:
        raise ValueError("Simpson 1/3 requires n to be even (multiple of 2)")
    
    if method == "Simpson 3/8" and n % 3 != 0:
        raise ValueError("Simpson 3/8 requires n to be a multiple of 3")

    x = np.linspace(a, b, n + 1)
    h = (b - a) / n
    y = f_num(x)

    approx = _integrate(f_num, x, y, h, method)

    xsym = sp.symbols("x")
    true_val = float(sp.integrate(expr, (xsym, a, b)))
    true_error = abs(true_val - approx)

    animation_frames = []
    
    if method == "Trapezoidal":
        for k in range(1, n + 1):
            curr_y = y[:k+1]
            curr_approx = h * (0.5 * curr_y[0] + np.sum(curr_y[1:-1]) + 0.5 * curr_y[-1])
            animation_frames.append({
                "k": k, "curr_approx": curr_approx, "x_points": x[:k+1], "y_points": y[:k+1], "method": method
            })
    elif method == "Simpson 1/3":
        for k in range(2, n + 1, 2):
            curr_y = y[:k+1]
            curr_approx = (h / 3) * (curr_y[0] + curr_y[-1] + 4 * np.sum(curr_y[1:-1:2]) + 2 * np.sum(curr_y[2:-2:2]))
            animation_frames.append({
                "k": k, "curr_approx": curr_approx, "x_points": x[:k+1], "y_points": y[:k+1], "method": method
            })
    elif method == "Simpson 3/8":
        for k in range(3, n + 1, 3):
            curr_y = y[:k+1]
            res = curr_y[0] + curr_y[-1]
            for i in range(1, len(curr_y) - 1):
                if i % 3 == 0: res += 2 * curr_y[i]
                else: res += 3 * curr_y[i]
            curr_approx = (3 * h / 8) * res
            animation_frames.append({
                "k": k, "curr_approx": curr_approx, "x_points": x[:k+1], "y_points": y[:k+1], "method": method
            })

    xr = np.linspace(a, b, 500)
    yr = f_num(xr)
    plot_data = {
        "title": f"Numerical Integration: {method} Rule",
        "xlabel": "x", "ylabel": "f(x)",
        "series": [{"x": xr, "y": yr, "type": "line", "label": "f(x)", "color": "#3b82f6"}],
        "legend": True
    }

    def custom_animation_update(ax, frame, plot_meta, frame_num, total_frames):
        ax.clear()
        for series in plot_meta['series']:
            ax.plot(series['x'], series['y'], color=series['color'], linewidth=2.5, alpha=0.3)
        
        xk, yk, method = frame['x_points'], frame['y_points'], frame['method']
        
        if method == "Trapezoidal":
            for i in range(len(xk) - 1):
                ax.fill([xk[i], xk[i], xk[i+1], xk[i+1]], [0, yk[i], yk[i+1], 0], 
                        color='#f97316', alpha=0.3, edgecolor='#ea580c', linewidth=1.5)
            ax.scatter(xk, yk, color='#ea580c', zorder=5, s=40, edgecolors='white')
            
        elif method == "Simpson 1/3":
            for i in range(0, len(xk) - 2, 2):
                xs = np.linspace(xk[i], xk[i+2], 50)
                x_sub, y_sub = xk[i:i+3], yk[i:i+3]
                L0 = (xs - x_sub[1]) * (xs - x_sub[2]) / ((x_sub[0] - x_sub[1]) * (x_sub[0] - x_sub[2]))
                L1 = (xs - x_sub[0]) * (xs - x_sub[2]) / ((x_sub[1] - x_sub[0]) * (x_sub[1] - x_sub[2]))
                L2 = (xs - x_sub[0]) * (xs - x_sub[1]) / ((x_sub[2] - x_sub[0]) * (x_sub[2] - x_sub[1]))
                ys = y_sub[0]*L0 + y_sub[1]*L1 + y_sub[2]*L2
                ax.fill_between(xs, 0, ys, color='#8b5cf6', alpha=0.3, edgecolor='#7c3aed', linewidth=1.5)
                ax.scatter(x_sub, y_sub, color='#7c3aed', zorder=5, s=40, edgecolors='white')

        elif method == "Simpson 3/8":
            for i in range(0, len(xk) - 3, 3):
                xs = np.linspace(xk[i], xk[i+3], 60)
                x_s, y_s = xk[i:i+4], yk[i:i+4]
                ys = np.zeros_like(xs)
                for j in range(4):
                    L = np.ones_like(xs)
                    for m in range(4):
                        if j != m: L *= (xs - x_s[m]) / (x_s[j] - x_s[m])
                    ys += y_s[j] * L
                ax.fill_between(xs, 0, ys, color='#10b981', alpha=0.3, edgecolor='#059669', linewidth=1.5)
                ax.scatter(x_s, y_s, color='#059669', zorder=5, s=40, edgecolors='white')

        ax.axhline(0, color='black', linewidth=1, alpha=0.5)
        ax.set_title(plot_meta['title'], fontsize=12, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.4)
        
        info = f"Method: {method}\nStep: {frame_num + 1} / {total_frames}\nPartial Result: {frame['curr_approx']:.6f}"
        ax.text(0.02, 0.95, info, transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='#cbd5e1'),
                fontsize=9, family='monospace')

    return {
        "text": {"Approx": f"{approx:.10f}", "True": f"{true_val:.10f}", "Error": f"{true_error:.3e}"},
        "table": {"headers": ["a", "b", "n", "Approx", "True Error"], 
                  "rows": [{"a": f"{a:.4f}", "b": f"{b:.4f}", "n": n, "Approx": f"{approx:.8f}", "True Error": f"{true_error:.3e}"}]},
        "plot": plot_data,
        "animation_available": True,
        "animation_frames": animation_frames,
        "animation_update": custom_animation_update,
        "animation_config": {"interval": 800, "repeat": True}
    }