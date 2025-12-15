import numpy as np

def metadata():
    return {
        "name": "Gauss-Seidel Method",
        "category": "Multiple Linear Equations",
        "description": "Iterative method to solve a linear system Ax = b.",
        "inputs": [
            {"name": "A", "label": "Matrix A (nested list)", "type": "nested_list", "default": "[[-8, 1, -2], [2, -6, -1], [-3, -1, 7]]"},
            {"name": "b", "label": "Vector b", "type": "list", "default": "[-20, -38, -34]"},
            {"name": "x0", "label": "Initial Guess x0", "type": "list", "default": "[0, 0, 0]"},
            {"name": "tol", "label": "Tolerance", "type": "float", "default": 1e-4},
            {"name": "max_iter", "label": "Max Iterations", "type": "int", "default": 100},
        ],
        "outputs": ["Solution", "Converged", "Diagonal Dominance"],
        "plot": True,
        "animation": False,
        "table": True
    }

def compute(A, b, x0, tol, max_iter):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    x = np.array(x0, dtype=float)
    n = len(b)
    history = []
    errors = []
    
    is_dominant = True
    for i in range(n):
        if abs(A[i, i]) < sum(abs(A[i, j]) for j in range(n) if i != j):
            is_dominant = False
            break

    converged = False
    for k in range(1, max_iter + 1):
        x_old = x.copy()
        for i in range(n):
            s1 = np.dot(A[i, :i], x[:i])
            s2 = np.dot(A[i, i+1:], x_old[i+1:])
            x[i] = (b[i] - s1 - s2) / A[i, i]
        
        error = np.linalg.norm(x - x_old, np.inf)
        errors.append(error)
        
        history.append({
            "Iter": k,
            "x": f"{x.tolist()}",
            "Error": f"{error:.2e}"
        })
        
        if error < tol:
            converged = True
            break

    plot_data = {
        "title": "Convergence History (Error vs Iteration)",
        "xlabel": "Iteration",
        "ylabel": "L-infinity Error",
        "series": [
            {
                "x": np.arange(1, len(errors) + 1),
                "y": np.array(errors),
                "label": "Error",
                "color": "#ef4444",
                "type": "line"
            }
        ],
        "legend": True
    }

    return {
        "text": {
            "Solution": f"{x.tolist()}",
            "Iterations": len(history),
            "Converged": "Yes" if converged else "No",
            "Diagonal Dominance": "Yes" if is_dominant else "No"
        },
        "plot": plot_data,
        "table": {
            "headers": ["Iter", "x", "Error"],
            "rows": history
        }
    }