import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd

def objective_function(x, y):
    """
    f(x,y) = sin²(x+y) + 5 + cos²y - exp(-(x² + y² + 146y + 54x + 6058)/25)
    """
    term1 = np.sin(x + y)**2
    term2 = 5
    term3 = np.cos(y)**2
    exponent = -(x**2 + y**2 + 146*y + 54*x + 6058) / 25
    term4 = -np.exp(exponent)
    return term1 + term2 + term3 + term4

def gradient(x, y):
    """
    Compute gradient of f(x,y)
    """
    # Partial derivative with respect to x
    df_dx = (2 * np.sin(x + y) * np.cos(x + y) - 
             np.exp(-(x**2 + y**2 + 146*y + 54*x + 6058)/25) * 
             (-(2*x + 54)/25))
    
    # Partial derivative with respect to y
    df_dy = (2 * np.sin(x + y) * np.cos(x + y) - 
             2 * np.cos(y) * np.sin(y) - 
             np.exp(-(x**2 + y**2 + 146*y + 54*x + 6058)/25) * 
             (-(2*y + 146)/25))
    
    return np.array([df_dx, df_dy])

def hessian(x, y):
    """
    Compute Hessian matrix of f(x,y)
    """
    # Second partial derivatives
    exp_term = np.exp(-(x**2 + y**2 + 146*y + 54*x + 6058)/25)
    
    # ∂²f/∂x²
    d2f_dx2 = (2 * (np.cos(x + y)**2 - np.sin(x + y)**2) - 
               exp_term * (-(2*x + 54)/25)**2 + 
               exp_term * (-2/25))
    
    # ∂²f/∂y²
    d2f_dy2 = (2 * (np.cos(x + y)**2 - np.sin(x + y)**2) - 
               2 * (np.cos(y)**2 - np.sin(y)**2) - 
               exp_term * (-(2*y + 146)/25)**2 + 
               exp_term * (-2/25))
    
    # ∂²f/∂x∂y
    d2f_dxdy = (2 * (np.cos(x + y)**2 - np.sin(x + y)**2) - 
                exp_term * (-(2*x + 54)/25) * (-(2*y + 146)/25))
    
    return np.array([[d2f_dx2, d2f_dxdy], 
                     [d2f_dxdy, d2f_dy2]])

def backtracking_line_search(f, grad, x, direction, alpha=0.01, beta=0.5):
    """
    Backtracking line search algorithm
    """
    t = 1.0
    f_x = f(x[0], x[1])
    grad_dot_dir = grad(x[0], x[1]) @ direction
    
    while f(x[0] + t * direction[0], x[1] + t * direction[1]) > f_x + alpha * t * grad_dot_dir:
        t *= beta
        if t < 1e-10:  # Prevent infinite loop
            break
    
    return t

def gradient_descent(f, grad, x0, max_iter=1000, tol=1e-6, alpha=0.01, beta=0.5):
    """
    Gradient descent with backtracking line search
    """
    x = x0.copy()
    trajectory = [x.copy()]
    f_values = [f(x[0], x[1])]
    grad_norms = [np.linalg.norm(grad(x[0], x[1]))]
    
    for i in range(max_iter):
        g = grad(x[0], x[1])
        direction = -g
        
        # Check convergence
        if np.linalg.norm(g) < tol:
            break
            
        # Line search
        t = backtracking_line_search(f, grad, x, direction, alpha, beta)
        
        # Update
        x = x + t * direction
        trajectory.append(x.copy())
        f_values.append(f(x[0], x[1]))
        grad_norms.append(np.linalg.norm(grad(x[0], x[1])))
    
    return {
        'solution': x,
        'f_value': f(x[0], x[1]),
        'trajectory': np.array(trajectory),
        'f_values': np.array(f_values),
        'grad_norms': np.array(grad_norms),
        'iterations': len(trajectory) - 1,
        'converged': np.linalg.norm(grad(x[0], x[1])) < tol
    }

def newton_method(f, grad, hess, x0, max_iter=1000, tol=1e-6, alpha=0.01, beta=0.5):
    """
    Newton's method with backtracking line search
    """
    x = x0.copy()
    trajectory = [x.copy()]
    f_values = [f(x[0], x[1])]
    newton_decrements = []
    
    for i in range(max_iter):
        g = grad(x[0], x[1])
        H = hess(x[0], x[1])
        
        # Compute Newton step
        try:
            direction = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            # If Hessian is singular, use gradient descent direction
            direction = -g
        
        # Newton decrement
        lambda_sq = g @ np.linalg.solve(H, g) if np.linalg.matrix_rank(H) == 2 else np.linalg.norm(g)**2
        newton_decrements.append(lambda_sq)
        
        # Check convergence
        if lambda_sq / 2 < tol:
            break
            
        # Line search
        t = backtracking_line_search(f, grad, x, direction, alpha, beta)
        
        # Update
        x = x + t * direction
        trajectory.append(x.copy())
        f_values.append(f(x[0], x[1]))
    
    return {
        'solution': x,
        'f_value': f(x[0], x[1]),
        'trajectory': np.array(trajectory),
        'f_values': np.array(f_values),
        'newton_decrements': np.array(newton_decrements),
        'iterations': len(trajectory) - 1,
        'converged': len(newton_decrements) > 0 and newton_decrements[-1] / 2 < tol
    }

def find_multiple_minima(f, grad, hess, domain_size=10000, num_starting_points=50):
    """
    Find multiple local minima by starting from random points
    """
    np.random.seed(42)  # For reproducibility
    
    minima_gd = []
    minima_newton = []
    
    for i in range(num_starting_points):
        # Generate random starting point within domain
        x0 = np.random.uniform(-domain_size/2, domain_size/2, 2)
        
        # Run both methods
        result_gd = gradient_descent(f, grad, x0)
        result_newton = newton_method(f, grad, hess, x0)
        
        minima_gd.append({
            'starting_point': x0,
            'solution': result_gd['solution'],
            'f_value': result_gd['f_value'],
            'iterations': result_gd['iterations'],
            'converged': result_gd['converged']
        })
        
        minima_newton.append({
            'starting_point': x0,
            'solution': result_newton['solution'],
            'f_value': result_newton['f_value'],
            'iterations': result_newton['iterations'],
            'converged': result_newton['converged']
        })
    
    # Sort minima by function value
    minima_gd.sort(key=lambda x: x['f_value'])
    minima_newton.sort(key=lambda x: x['f_value'])
    
    return minima_gd, minima_newton

def plot_results(f, grad, hess, minima_gd, minima_newton, domain_size=1000):
    """
    Create visualization of results
    """
    fig = plt.figure(figsize=(20, 15))
    
    # Create mesh for contour plot
    x = np.linspace(-domain_size/2, domain_size/2, 100)
    y = np.linspace(-domain_size/2, domain_size/2, 100)
    X, Y = np.meshgrid(x, y)
    Z = f(X, Y)
    
    # Plot 1: Function contour with minima
    ax1 = fig.add_subplot(2, 3, 1)
    contour = ax1.contour(X, Y, Z, levels=50)
    ax1.clabel(contour, inline=True, fontsize=8)
    
    # Plot gradient descent minima
    for i, min_gd in enumerate(minima_gd[:10]):  # Plot first 10 minima
        ax1.plot(min_gd['solution'][0], min_gd['solution'][1], 'ro', markersize=8, label='GD' if i == 0 else "")
    
    # Plot Newton minima
    for i, min_nt in enumerate(minima_newton[:10]):
        ax1.plot(min_nt['solution'][0], min_nt['solution'][1], 'bs', markersize=8, label='Newton' if i == 0 else "")
    
    ax1.set_xlabel('x')
    ax1.set_ylabel('y')
    ax1.set_title('Function Contour with Local Minima')
    ax1.legend()
    ax1.grid(True)
    
    # Plot 2: 3D surface plot
    ax2 = fig.add_subplot(2, 3, 2, projection='3d')
    surf = ax2.plot_surface(X, Y, Z, cmap=cm.viridis, alpha=0.8)
    ax2.set_xlabel('x')
    ax2.set_ylabel('y')
    ax2.set_zlabel('f(x,y)')
    ax2.set_title('3D Surface Plot')
    
    # Plot 3: Comparison of function values
    ax3 = fig.add_subplot(2, 3, 3)
    f_values_gd = [minima['f_value'] for minima in minima_gd[:20]]
    f_values_newton = [minima['f_value'] for minima in minima_newton[:20]]
    
    ax3.plot(range(len(f_values_gd)), f_values_gd, 'ro-', label='Gradient Descent')
    ax3.plot(range(len(f_values_newton)), f_values_newton, 'bs-', label='Newton')
    ax3.set_xlabel('Minimum Index')
    ax3.set_ylabel('Function Value')
    ax3.set_title('Comparison of Minimum Values Found')
    ax3.legend()
    ax3.grid(True)
    
    # Plot 4: Comparison of iterations
    ax4 = fig.add_subplot(2, 3, 4)
    iterations_gd = [minima['iterations'] for minima in minima_gd[:20] if minima['converged']]
    iterations_newton = [minima['iterations'] for minima in minima_newton[:20] if minima['converged']]
    
    ax4.boxplot([iterations_gd, iterations_newton], labels=['Gradient Descent', 'Newton'])
    ax4.set_ylabel('Iterations to Convergence')
    ax4.set_title('Convergence Speed Comparison')
    ax4.grid(True)
    
    # Plot 5: Convergence rate example
    ax5 = fig.add_subplot(2, 3, 5)
    # Run one example to show convergence
    x0_example = np.array([100, -100])
    result_gd_ex = gradient_descent(f, grad, x0_example)
    result_nt_ex = newton_method(f, grad, hess, x0_example)
    
    ax5.semilogy(range(len(result_gd_ex['f_values'])), 
                result_gd_ex['f_values'] - np.min(result_gd_ex['f_values']), 
                'r-', label='Gradient Descent')
    ax5.semilogy(range(len(result_nt_ex['f_values'])), 
                result_nt_ex['f_values'] - np.min(result_nt_ex['f_values']), 
                'b-', label='Newton')
    ax5.set_xlabel('Iteration')
    ax5.set_ylabel('f(x) - f* (log scale)')
    ax5.set_title('Convergence Rate Example')
    ax5.legend()
    ax5.grid(True)
    
    plt.tight_layout()
    return fig

def main():
    """
    Main function to run the analysis
    """
    print("Unconstrained Minimization Analysis")
    print("=" * 50)
    
    # Find multiple minima
    print("Finding multiple local minima...")
    minima_gd, minima_newton = find_multiple_minima(objective_function, gradient, hessian)
    
    # Print results
    print("\nTop 10 Minima Found by Gradient Descent:")
    print("Index | Function Value | Iterations | Converged | Solution (x,y)")
    print("-" * 80)
    for i, min_gd in enumerate(minima_gd[:10]):
        print(f"{i+1:5d} | {min_gd['f_value']:14.6f} | {min_gd['iterations']:10d} | {min_gd['converged']:9} | ({min_gd['solution'][0]:.4f}, {min_gd['solution'][1]:.4f})")
    
    print("\nTop 10 Minima Found by Newton's Method:")
    print("Index | Function Value | Iterations | Converged | Solution (x,y)")
    print("-" * 80)
    for i, min_nt in enumerate(minima_newton[:10]):
        print(f"{i+1:5d} | {min_nt['f_value']:14.6f} | {min_nt['iterations']:10d} | {min_nt['converged']:9} | ({min_nt['solution'][0]:.4f}, {min_nt['solution'][1]:.4f})")
    
    # Statistical comparison
    converged_gd = [m for m in minima_gd if m['converged']]
    converged_newton = [m for m in minima_newton if m['converged']]
    
    print(f"\nStatistical Summary:")
    print(f"Gradient Descent - Converged: {len(converged_gd)}/{len(minima_gd)}")
    print(f"Newton's Method - Converged: {len(converged_newton)}/{len(minima_newton)}")
    
    if converged_gd:
        avg_iter_gd = np.mean([m['iterations'] for m in converged_gd])
        best_f_gd = min([m['f_value'] for m in converged_gd])
        print(f"Gradient Descent - Average iterations: {avg_iter_gd:.2f}, Best f-value: {best_f_gd:.6f}")
    
    if converged_newton:
        avg_iter_nt = np.mean([m['iterations'] for m in converged_newton])
        best_f_nt = min([m['f_value'] for m in converged_newton])
        print(f"Newton's Method - Average iterations: {avg_iter_nt:.2f}, Best f-value: {best_f_nt:.6f}")
    
    # Create plots - NOW PASSING grad AND hess PARAMETERS
    print("\nGenerating plots...")
    fig = plot_results(objective_function, gradient, hessian, minima_gd, minima_newton, domain_size=1000)
    plt.savefig('minimization_results.png', dpi=300, bbox_inches='tight')
    plt.show()