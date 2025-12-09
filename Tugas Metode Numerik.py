"""
Demonstrasi pemecahan sistem persamaan non-linear (M06)

Sistem:
  f1(x,y) = x^2 + x*y - 10 = 0
  f2(x,y) = y + 3*x*y^2 - 57 = 0

NIM = 21120123130076 -> NIMx = 76 mod 4 = 0 -> gunakan g1A & g2A

Fungsi iterasi sesuai soal:
 g1A: x_{r+1} = (10 - x_r^2) / y_r
 g2A: y_{r+1} = 57 - 3 * x_{r+1} * y_r^2

Metode yang diimplementasikan:
 - Iterasi titik tetap: Jacobi dan Seidel (menggunakan g1A,g2A pada NIMx=0)
 - Newton-Raphson untuk sistem 2x2
 - Secant untuk persamaan tereduksi h(y) setelah menyelesaikan x dari f1

Toleransi: 1e-6
"""

import math

TOL = 1e-6
MAXIT = 200

# Sistem
def f1(x, y):
    return x * x + x * y - 10

def f2(x, y):
    return y + 3 * x * y * y - 57

# g1A and g2A (as given)
def g1A(x, y):
    if abs(y) < 1e-14:
        return float('nan')
    return (10 - x * x) / y

def g2A_using_xnext(x_next, y):
    return 57 - 3 * x_next * (y * y)

def g2A_using_xprev(x_prev, y):
    return 57 - 3 * x_prev * (y * y)

# Optional g1B/g2B (basic forms; not used for NIMx=0 but provided)
def g1B(x, y):
    return 10 - x * y

def g2B(x_next, y):
    v = (57 - y) / (3 * x_next) if abs(x_next) > 1e-14 else -1.0
    return math.sqrt(v) if v >= 0 else float('nan')

# Fixed-point for g1A,g2A
def fixed_point_g1A_g2A(x0, y0, method='jacobi'):
    x, y = x0, y0
    history = []
    for k in range(1, MAXIT + 1):
        x_new = g1A(x, y)
        if method.lower() == 'jacobi':
            y_new = g2A_using_xprev(x, y)
        else:
            y_new = g2A_using_xnext(x_new, y)
        res = math.hypot(f1(x_new, y_new), f2(x_new, y_new))
        history.append((k, x_new, y_new, res))
        if res < TOL:
            return history
        x, y = x_new, y_new
    return history

# Newton-Raphson for system
def newton_system(x0, y0):
    x, y = x0, y0
    history = []
    for k in range(1, MAXIT + 1):
        F1 = f1(x, y)
        F2 = f2(x, y)
        J11 = 2 * x + y
        J12 = x
        J21 = 3 * (y * y)
        J22 = 1 + 6 * x * y
        det = J11 * J22 - J12 * J21
        if abs(det) < 1e-14:
            raise RuntimeError('Jacobian singular or nearly singular')
        # solve J * [dx;dy] = -F
        dx = (-F1 * J22 + F2 * J12) / det
        dy = (-F2 * J11 + F1 * J21) / det
        x = x + dx
        y = y + dy
        res = math.hypot(f1(x, y), f2(x, y))
        history.append((k, x, y, res))
        if res < TOL:
            return history
    return history

# Secant on reduced scalar h(y): eliminate x from f1 by solving quadratic
def x_from_y_quadratic(y):
    # x^2 + x*y - 10 = 0 -> x = [-y +/- sqrt(y^2 + 40)]/2
    disc = y * y + 40
    s = math.sqrt(disc)
    x_plus = (-y + s) / 2
    x_minus = (-y - s) / 2
    # heuristic: pick x_plus (gives typically positive x for positive y)
    return x_plus

def h_of_y(y):
    x = x_from_y_quadratic(y)
    return f2(x, y)

def secant_on_h(y0, y1):
    f0 = h_of_y(y0)
    f1v = h_of_y(y1)
    history = [(0, y0, f0), (1, y1, f1v)]
    for k in range(2, MAXIT + 1):
        denom = (f1v - f0)
        if abs(denom) < 1e-14:
            break
        y2 = y1 - f1v * (y1 - y0) / denom
        f2v = h_of_y(y2)
        history.append((k, y2, f2v))
        if abs(f2v) < TOL:
            x2 = x_from_y_quadratic(y2)
            return history, (x2, y2)
        y0, f0, y1, f1v = y1, f1v, y2, f2v
    x_last = x_from_y_quadratic(y1)
    return history, (x_last, y1)

# Print helpers
def print_fp_history(history, title):
    print('\n' + title)
    print('iter    x           y           res')
    for k, x, y, res in history[:200]:
        print(f'{k:3d}   {x: .10f}  {y: .10f}  {res:.3e}')

def print_secant_history(history, title):
    print('\n' + title)
    print('iter    y           h(y)')
    for k, y, hv in history:
        print(f'{k:3d}   {y: .10f}  {hv:.3e}')

# Main
def main():
    print('Sistem: f1=x^2 + x*y -10 = 0 ; f2 = y + 3*x*y^2 -57 = 0')
    print('NIMx = 76 mod 4 = 0 -> gunakan g1A & g2A')

    x0, y0 = 1.5, 3.5

    hist_j = fixed_point_g1A_g2A(x0, y0, method='jacobi')
    print_fp_history(hist_j, 'Fixed-point (Jacobi) with g1A,g2A:')

    hist_s = fixed_point_g1A_g2A(x0, y0, method='seidel')
    print_fp_history(hist_s, 'Fixed-point (Seidel) with g1A,g2A:')

    hist_nr = newton_system(x0, y0)
    print_fp_history(hist_nr, 'Newton-Raphson (system):')

    hist_sec, sol_sec = secant_on_h(2.0, 3.0)
    print_secant_history(hist_sec, 'Secant on h(y):')
    print('\nSecant solution (x,y) ≈', sol_sec)

    print('\nAnalisis singkat:')
    print('- Jika fixed-point (Jacobi/Seidel) tidak konvergen, kemungkinan bentuk g tidak kontraktif di sekitar tebakan awal.')
    print('- Newton biasanya memberikan konvergensi kuadratik ketika dekat solusi.')
    print('- Secant pada persamaan tereduksi memberikan konvergensi superlinear.')

if __name__ == '__main__':
    main()
