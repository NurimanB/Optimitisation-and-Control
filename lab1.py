"""
Simple, easy-to-read Big-M simplex solver.

This file keeps the same functionality as before but uses shorter, clearer names
and plain-language comments so it's easier to follow.

Usage:
  - Programmatically: call simplex(c, A, b, senses=None)
  - From command line: python lab1.py --auto   (runs example)

The solver supports constraints of the forms: <=, >=, =
"""

import numpy as np
import re

VAR_PATTERN = re.compile(r'([+-]?\d*\.?\d*(?:e[+-]?\d+)?)([a-zA-Z]\w*)')
NUM_PATTERN = re.compile(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?', re.IGNORECASE)
# Large number for ratio test and Big-M penalty
INF = 1e20
BIG_M = 1e6


def build_tableau(c, A, b, senses):
    """Create the initial simplex tableau with slacks and artificials.

    c: objective coeffs (length n)
    A: constraint matrix (m x n)
    b: RHS (length m)
    senses: list of '<=', '>=', or '=' for each constraint

    Returns: tableau (numpy array), var_names (list), basic_vars (list of indices)
    """
    m, n = A.shape
    names = [f'x{j+1}' for j in range(n)]

    # Start with the original A and b
    A_ext = A.astype(float).copy()
    rhs = b.astype(float).copy()

    artificial_cols = []

    # For each constraint, add slack/surplus/artificial as needed
    for i, s in enumerate(senses):
        if s == '<=':
            col = np.zeros((m, 1))
            col[i, 0] = 1.0
            A_ext = np.hstack([A_ext, col])
            names.append(f's{len(names)-n+1}')
        elif s == '>=':
            # surplus (-1)
            col_s = np.zeros((m, 1))
            col_s[i, 0] = -1.0
            A_ext = np.hstack([A_ext, col_s])
            names.append(f's{len(names)-n+1}')
            # artificial (+1)
            col_a = np.zeros((m, 1))
            col_a[i, 0] = 1.0
            A_ext = np.hstack([A_ext, col_a])
            names.append(f'a{len(artificial_cols)+1}')
            artificial_cols.append(A_ext.shape[1]-1)
        elif s == '=':
            # artificial only
            col_a = np.zeros((m, 1))
            col_a[i, 0] = 1.0
            A_ext = np.hstack([A_ext, col_a])
            names.append(f'a{len(artificial_cols)+1}')
            artificial_cols.append(A_ext.shape[1]-1)
        else:
            raise ValueError('Invalid sense: ' + str(s))

    total_vars = A_ext.shape[1]

    # Build tableau: rows = m constraints + 1 objective row; cols = total_vars + RHS
    tableau = np.zeros((m+1, total_vars+1))
    tableau[:m, :total_vars] = A_ext
    tableau[:m, -1] = rhs

    # Objective row: for max problem, we put -c in the row
    obj = np.zeros(total_vars)
    obj[:n] = -c

    # Penalize artificial variables by BIG_M
    for col in artificial_cols:
        obj[col] = BIG_M

    tableau[-1, :total_vars] = obj

    # Find initial basic variables (slack or artificial columns that are unit columns)
    basic_vars = []
    for i in range(m):
        for col in range(n, total_vars):
            colvec = tableau[:m, col]
            if abs(colvec[i] - 1.0) < 1e-9 and np.all(np.abs(np.delete(colvec, i)) < 1e-9):
                basic_vars.append(col)
                break

    # If there are artificials, adjust objective: subtract M * (row of the artificial)
    for acol in artificial_cols:
        for i in range(m):
            if abs(tableau[i, acol] - 1.0) < 1e-9:
                tableau[-1, :] -= BIG_M * tableau[i, :]
                break

    return tableau, names, basic_vars


def pivot(tableau, enter_col, leave_row):
    """Perform pivot operation: make entering var basic and clear column."""
    rows, cols = tableau.shape
    pivot_val = tableau[leave_row, enter_col]
    tableau[leave_row, :] = tableau[leave_row, :] / pivot_val
    for r in range(rows):
        if r == leave_row:
            continue
        tableau[r, :] = tableau[r, :] - tableau[r, enter_col] * tableau[leave_row, :]


def _format_number(val):
    """Format numbers for tableau display."""
    if abs(val) < 1e-9:
        val = 0.0
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f'{val:.4f}'.rstrip('0').rstrip('.')


def _print_tableau(table, names, basic, iteration):
    """Pretty-print the current tableau to match the expected layout."""
    num_vars = len(names)
    headers = ['Basic', 'z'] + names + ['Solution']
    rows = []
    rows.append(['z', '1'] + [_format_number(table[-1, j]) for j in range(num_vars)] + [_format_number(table[-1, -1])])
    for i, var_idx in enumerate(basic):
        basic_name = names[var_idx]
        row_vals = ['0'] + [_format_number(table[i, j]) for j in range(num_vars)] + [_format_number(table[i, -1])]
        rows.append([basic_name] + row_vals)

    col_widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            col_widths[idx] = max(col_widths[idx], len(cell))

    total_width = sum(col_widths) + 3 * (len(headers) - 1)
    border = '=' * total_width
    divider = '-' * total_width

    print(border)
    print(f'ITERATION {iteration}')
    print(border)
    header_line = ' | '.join(headers[i].ljust(col_widths[i]) for i in range(len(headers)))
    print(header_line)
    print(divider)
    for row in rows:
        line = ' | '.join(row[i].ljust(col_widths[i]) for i in range(len(headers)))
        print(line)
    print(border)
    print()


def _print_pivot_choice(enter_name, leave_name):
    print(f'Entering variable: {enter_name}')
    print(f'Leaving variable: {leave_name}')
    print()


def _print_final_results(status, sol, obj):
    lines = [
        f'Status: {status}',
        f'x: {sol}',
        f'Objective: {obj}'
    ]
    width = max(len(line) for line in lines + ['FINAL RESULTS']) + 4
    border = '=' * width
    print(border)
    print('FINAL RESULTS')
    print(border)
    print()
    for line in lines:
        print(line)
    print(border)
    print()


def simplex(c, A, b, senses=None, verbose=False):
    """Solve a max problem using Big-M tableau method.

    Returns: (status, solution_vector, objective_value)
    status is 'optimal', 'unbounded', or 'infeasible'.
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)

    m, n = A.shape
    if senses is None:
        senses = ['<='] * m
    if len(senses) != m:
        raise ValueError('senses length must equal number of constraints')

    table, names, basic = build_tableau(c, A, b, senses)
    rows, cols = table.shape
    num_constraints = rows - 1
    num_total_vars = cols - 1

    max_iters = 1000
    it = 0
    while it < max_iters:
        if verbose:
            _print_tableau(table, names, basic, it)

        reduced = table[-1, :-1]
        # If all reduced costs >= 0, we are optimal
        if np.all(reduced >= -1e-9):
            sol = np.zeros(num_total_vars)
            for r, var in enumerate(basic):
                sol[var] = table[r, -1]
            status = 'optimal'
            obj_val = table[-1, -1]
            if verbose:
                _print_final_results(status, sol[:n], obj_val)
            return status, sol[:n], obj_val

        # Choose entering variable (most negative reduced cost)
        enter = int(np.argmin(reduced))

        # Ratio test: only over constraint rows
        ratios = []
        for r in range(num_constraints):
            a_ij = table[r, enter]
            if a_ij > 1e-12:
                ratios.append(table[r, -1] / a_ij)
            else:
                ratios.append(INF)
        leave = int(np.argmin(ratios))
        if ratios[leave] == INF:
            if verbose:
                print('Problem is unbounded.')
            return 'unbounded', None, None

        leave_name = names[basic[leave]]
        if verbose:
            _print_pivot_choice(names[enter], leave_name)

        pivot(table, enter, leave)
        basic[leave] = enter
        it += 1

    if verbose:
        print('Maximum iterations reached without finding optimal solution.')
    raise RuntimeError('Maximum iterations reached')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Simple Big-M simplex solver (readable)')
    parser.add_argument('--auto', action='store_true', help='Run example')
    parser.add_argument('--quiet', action='store_true', help='Less printing')
    args = parser.parse_args()

    if args.auto:
        c = np.array([3, 2])
        A = np.array([[2, 1], [2, 3], [3, 1]])
        b = np.array([18, 42, 24])
        status, sol, obj = simplex(c, A, b, verbose=not args.quiet)
        print('Status:', status)
        print('x:', sol)
        print('Objective:', obj)
    else:
        print('Interactive LP input')
        n = int(input('Number of decision variables n: '))
        m = int(input('Number of constraints m: '))
        print(f'Enter {n} objective coefficients (space-separated):')
        c = np.array([float(x) for x in input().split()])
        A = np.zeros((m, n))
        senses = []
        b = np.zeros(m)
        default_names = [f'x{j+1}' for j in range(n)]
        shorthand_names = ['x', 'y', 'z', 'w', 'v', 'u', 't', 's', 'r', 'q']
        name_map = {}
        for idx in range(n):
            name_map[default_names[idx].lower()] = idx
            if idx < len(shorthand_names):
                name_map[shorthand_names[idx].lower()] = idx
        print('Enter each constraint in one line, e.g. "constraint 1: 1x + 4y >= 5" or "2x1 - 3x2 = 7".')
        for i in range(m):
            raw = input(f'Constraint {i+1}: ').strip()
            if ':' in raw:
                raw = raw.split(':', 1)[1].strip()
            if '<=' in raw:
                lhs, rhs = raw.split('<=', 1)
                sense = '<='
            elif '>=' in raw:
                lhs, rhs = raw.split('>=', 1)
                sense = '>='
            elif '=' in raw:
                lhs, rhs = raw.split('=', 1)
                sense = '='
            else:
                raise ValueError('Constraint must contain <=, >=, or =')
            row = np.zeros(n)
            lhs_clean = lhs.replace(' ', '')
            pattern = re.compile(r'([+-]?\d*\.?\d*(?:e[+-]?\d+)?)([a-zA-Z]\w*)')
            matched = False
            for coef_str, var_name in pattern.findall(lhs_clean):
                matched = True
                coef_str = coef_str.strip()
                if coef_str in ('', '+', '-'):
                    coef = 1.0 if coef_str != '-' else -1.0
                else:
                    coef = float(coef_str)
                var_idx = name_map.get(var_name.lower())
                if var_idx is None:
                    raise ValueError(f'Unknown variable "{var_name}" in constraint; use {default_names}')
                row[var_idx] += coef
            if not matched:
                numeric_tokens = re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?', lhs.replace('+', ' ').replace('-', ' -'))
                if len(numeric_tokens) != n:
                    raise ValueError('No variable terms found in constraint and coefficient count does not match variable count')
                row[:] = [float(token) for token in numeric_tokens]
            A[i, :] = row
            senses.append(sense)
            b[i] = float(rhs.strip())
        status, sol, obj = simplex(c, A, b, senses=senses, verbose=not args.quiet)
        if args.quiet:
            print('Status:', status)
            print('x:', sol)
            print('Objective:', obj)
