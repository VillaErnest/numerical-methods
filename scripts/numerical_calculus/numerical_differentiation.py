import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr, standard_transformations, implicit_multiplication_application
)

def metadata():
    return {
        "name": "Numerical Differentiation",
        "category": "Differentiation",
        "description": "Approximates derivatives using finite difference formulas.",
        "inputs": [
            {"name": "f", "label": "f(x)", "type": "string", "default": "sin(x)"},
            {"name": "x", "label": "Point x", "type": "float", "default": 0.0},
            {"name": "h", "label": "Step size h", "type": "float", "default": 0.1},
            {"name": "order", "label": "Derivative order", "type": "choice", "choices": [1, 2, 3, 4], "default": 1},
            {"name": "method", "label": "Method", "type": "choice",
             "choices": ["Forward", "Backward", "Centered"], "default": "Centered"},
            {"name": "accuracy", "label": "Accuracy", "type": "choice",
             "choices": ["Low", "High"], "default": "High"},
        ],
        "outputs": ["Approximate Value", "True Value", "True Error"],
        "plot": True,
        "table": True
    }

def _parse_function(expr_str):
    x = sp.symbols("x")
    expr = parse_expr(
        expr_str.replace("^", "**"),
        transformations=standard_transformations + (implicit_multiplication_application,)
    )
    f_num = sp.lambdify(x, expr, modules="numpy")
    return expr, f_num

def _differentiate(f, x, h, method, order, accuracy):
    try:
        if accuracy == "Low":

            if order == 1:
                if method == "Forward":
                    return (f(x + h) - f(x)) / h
                if method == "Backward":
                    return (f(x) - f(x - h)) / h
                if method == "Centered":
                    return (f(x + h) - f(x - h)) / (2 * h)

            if order == 2 and method == "Centered":
                return (f(x + h) - 2*f(x) + f(x - h)) / h**2

            if order == 3 and method == "Centered":
                return (f(x + 2*h) - 2*f(x + h) + 2*f(x - h) - f(x - 2*h)) / (2*h**3)

            if order == 4 and method == "Centered":
                return (f(x + 2*h) - 4*f(x + h) + 6*f(x)
                        - 4*f(x - h) + f(x - 2*h)) / h**4
        else:
            if order == 1 and method == "Centered":
                return (f(x - 2*h) - 8*f(x - h)
                        + 8*f(x + h) - f(x + 2*h)) / (12*h)

            if order == 2 and method == "Centered":
                return (-f(x + 2*h) + 16*f(x + h)
                        - 30*f(x) + 16*f(x - h)
                        - f(x - 2*h)) / (12*h**2)

            if order == 3 and method == "Centered":
                return (-f(x - 3*h) + 8*f(x - 2*h)
                        - 13*f(x - h) + 13*f(x + h)
                        - 8*f(x + 2*h) + f(x + 3*h)) / (8*h**3)

            if order == 4 and method == "Centered":
                return (-f(x - 3*h) + 12*f(x - 2*h)
                        - 39*f(x - h) + 56*f(x)
                        - 39*f(x + h) + 12*f(x + 2*h)
                        - f(x + 3*h)) / (6*h**4)

    except Exception:
        pass

    return np.nan

def compute(f, x, h, order, method, accuracy):
    expr, f_num = _parse_function(f)
    order = int(order)

    xsym = sp.symbols("x")
    true_expr = sp.diff(expr, xsym, order)
    true_val = float(true_expr.subs(xsym, x))

    approx = _differentiate(f_num, x, h, method, order, accuracy)
    true_error = abs(true_val - approx)

    table = {
        "headers": ["x", "h", "Approx", "True", "True Error"],
        "rows": [{
            "x": f"{x:.6f}",
            "h": f"{h:.6f}",
            "Approx": f"{approx:.10f}",
            "True": f"{true_val:.10f}",
            "True Error": f"{true_error:.3e}"
        }]
    }

    xr = np.linspace(x - 5*h, x + 5*h, 200)
    yr = f_num(xr)

    plot = {
        "title": "Numerical Differentiation",
        "xlabel": "x",
        "ylabel": "f(x)",
        "series": [
            {"x": xr, "y": yr, "label": "f(x)", "type": "line", "color": "#3b82f6"},
            {"x": [x], "y": [f_num(x)], "label": "Point", "type": "scatter", "color": "#f97316"}
        ],
        "legend": True
    }

    return {
        "text": {
            "Approximate Value": f"{approx:.10f}",
            "True Value": f"{true_val:.10f}",
            "True Error": f"{true_error:.3e}"
        },
        "table": table,
        "plot": plot
    }
