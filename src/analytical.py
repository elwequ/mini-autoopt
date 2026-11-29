"""Symbolic identities and high-precision reference calculations for quadratic GD.

SymPy checks identities, not arbitrary mathematical prose. mpmath computes
numerical reference maxima, not certified interval bounds.
"""
from itertools import permutations
import mpmath as mp
import sympy as sp


def symbolic_checks():
    """Return reproducible exact checks; all parameters here are symbolic."""
    mu, L, h, lam, t, u, v, s = sp.symbols('mu L h lambda t u v s', positive=True)
    x = (L + mu) / (L - mu)
    c, r = (L + mu) / 2, (L - mu) / 2
    checks = []

    def check(name, expr):
        residual = sp.factor(sp.cancel(expr))
        checks.append({'name': name, 'passed': bool(residual == 0),
                       'residual': str(residual)})

    # Symbolic symmetric matrix, independent of the diagonal representation.
    a, d, b, e1, e2, y1, y2 = sp.symbols('a d b e1 e2 y1 y2', real=True)
    A = sp.Matrix([[a, b], [b, d]])
    e, y = sp.Matrix([e1, e2]), sp.Matrix([y1, y2])
    linear = A * y  # y is the optimum, so b_vector=A*y
    z = y + e
    residual = z - h * (A*z - linear) - y - (sp.eye(2)-h*A)*e
    for i, value in enumerate(residual):
        check(f'error_recurrence_coordinate_{i+1}', value)
    commutator = (sp.eye(2)-u*A)*(sp.eye(2)-v*A) - (sp.eye(2)-v*A)*(sp.eye(2)-u*A)
    for i, value in enumerate(commutator):
        check(f'commutation_entry_{i+1}', value)
    check('spectral_interval_mapping_left', (c-r)-mu)
    check('spectral_interval_mapping_right', (c+r)-L)
    check('optimal_constant_step_balance', 1-2*mu/(L+mu)+(1-2*L/(L+mu)))
    check('constant_step_contraction', 1-2*mu/(L+mu)-(L-mu)/(L+mu))
    check('scale_invariance', 1-(h/s)*(s*lam)-(1-h*lam))
    check('chebyshev_normalization_at_zero', (c-0)/r-x)
    # p_2 from the two reciprocal roots: c ± r/sqrt(2).
    p2 = (1-lam/(c-r/sp.sqrt(2)))*(1-lam/(c+r/sp.sqrt(2)))
    # Rational simplification after factoring out the conjugate roots.
    check('chebyshev_degree_two_factorization', sp.simplify(p2 - sp.chebyshevt(2,(c-lam)/r)/sp.chebyshevt(2,x)))
    check('degree_two_not_zero_at_degree_one_root', sp.chebyshevt(2,0)+1)
    # Exact counterexample: same final polynomial, different prefix maxima.
    check('two_step_counterexample_final_at_endpoint', (1-sp.Rational(1,3))*(1-sp.Rational(1,2))-sp.Rational(1,3))
    check('two_step_counterexample_critical_value', (1-sp.Rational(5,6))*(1-sp.Rational(5,4))+sp.Rational(1,24))
    return checks


def reference_prefixes(steps, mu, L, dps=60):
    """Evaluate all prefix maxima with high precision using Rolle's theorem.

    Between consecutive distinct real roots, p'/p is strictly decreasing
    from +infinity to -infinity. Bisection finds the unique stationary point.
    This implementation uses global adjacent-root intervals (not a grid or
    scipy), and evaluates the original product. Decimal inputs are interpreted
    as their printed decimal values. Returns ordinary floats for JSON export.
    """
    with mp.workdps(dps):
        a, b = mp.mpf(str(mu)), mp.mpf(str(L))
        hs = [mp.mpf(str(h)) for h in steps]
        if not (mp.isfinite(a) and mp.isfinite(b) and 0 < a < b and hs and
                all(mp.isfinite(h) and h > 0 for h in hs)):
            raise ValueError('Expected finite 0 < mu < L and positive steps')
        errors, optimal = [], []
        x = (b+a)/(b-a)
        for k in range(1,len(hs)+1):
            prefix = hs[:k]
            roots = [1/h for h in prefix]
            distinct = sorted(set(roots))
            candidates = [a,b]
            for left,right in zip(distinct,distinct[1:]):
                if right <= a or left >= b:
                    continue
                lo, hi = left, right
                # Fixed iterations provide ample precision for the small
                # horizons in this project, without dependence on scipy.
                for _ in range(4*dps):
                    mid = (lo+hi)/2
                    if mid == lo or mid == hi:
                        break
                    value = mp.fsum(1/(mid-root) for root in roots)
                    if value > 0:
                        lo = mid
                    elif value < 0:
                        hi = mid
                    else:
                        lo = hi = mid
                        break
                critical = (lo+hi)/2
                if a <= critical <= b:
                    candidates.append(critical)
            errors.append(max(abs(mp.fprod(1-h*z for h in prefix)) for z in candidates))
            # Chebyshev recurrence in high precision, separate from cosh.
            optimal.append(1/mp.chebyt(k,x))
        ratios = [e/o for e,o in zip(errors,optimal)]
        return {'prefix_errors': list(map(float,errors)),
                'optimal_errors': list(map(float,optimal)),
                'error_ratios': list(map(float,ratios)),
                'final_error': float(errors[-1]), 'anytime_score': float(max(ratios)),
                'worst_iteration': ratios.index(max(ratios))+1}


def exact_chebyshev_optimum(mu, L, N):
    """Exact rational R*_N for rational interval endpoints."""
    a,b = sp.Rational(str(mu)),sp.Rational(str(L))
    if not 0 < a < b or N < 1:
        raise ValueError('Invalid interval or horizon')
    return 1/sp.chebyshevt(N,(b+a)/(b-a))


def chebyshev_permutation_search(mu,L,N):
    """Exhaustive search over a fixed Chebyshev multiset (N<=7 only).

    It is not a global search over all positive real step sequences.
    Uses the production numerical verifier to score each permutation.
    """
    from src.optimizer import QuadraticFunctionOptimizer
    from src.verifier import QuadraticFunctionVerifier
    if not 1 <= N <= 7:
        raise ValueError('Enumeration restricted to 1 <= N <= 7')
    steps = QuadraticFunctionOptimizer(mu=mu,L=L,N=N).chebyshev_steps()
    best = None
    count = 0
    for p in permutations(steps.tolist()):
        j = QuadraticFunctionVerifier(steps=p,mu=mu,L=L,N=N).verified_anytime_score()
        count += 1
        if best is None or j < best[0]:
            best = (j,p)
    return {'mu':mu,'L':L,'N':N,'permutations':count,'J':best[0],
            'steps':list(best[1])}
