import math
import pytest
import sympy as sp
from src.analytical import (symbolic_checks, reference_prefixes,
                            exact_chebyshev_optimum, chebyshev_permutation_search)
from src.optimizer import QuadraticFunctionOptimizer
from src.verifier import QuadraticFunctionVerifier


def test_symbolic_identities():
    checks=symbolic_checks()
    assert checks and all(c['passed'] for c in checks), checks


@pytest.mark.parametrize('N,expected', [(1,sp.Rational(3,5)),(2,sp.Rational(9,41))])
def test_exact_chebyshev(N,expected):
    assert exact_chebyshev_optimum(1,4,N)==expected


@pytest.mark.parametrize('steps,expected', [([0.4],0.6),([0.4,0.4],0.36),
    ([1,0.25],9/16),([1/3,1/2],1/3),([0.1,0.1,0.1],0.9**3),([2,3],77)])
def test_reference_maxima(steps,expected):
    assert reference_prefixes(steps,1,4)['final_error']==pytest.approx(expected,rel=1e-12)


@pytest.mark.parametrize('L,N',[(2,15),(10,10),(30,5)])
def test_chebyshev_reference(L,N):
    h=QuadraticFunctionOptimizer(mu=1,L=L,N=N).chebyshev_steps()
    expected=float(exact_chebyshev_optimum(1,L,N))
    assert reference_prefixes(h,1,L)['final_error']==pytest.approx(expected,rel=1e-9,abs=0)


def test_anytime_order_sensitivity():
    a=reference_prefixes([1/3,1/2],1,4)
    b=reference_prefixes([1/2,1/3],1,4)
    assert a['final_error']==pytest.approx(b['final_error'])
    assert a['anytime_score']==pytest.approx(41/27)
    assert b['anytime_score']==pytest.approx(5/3)


def test_rescaling():
    a=reference_prefixes([0.15,0.5],1,10)
    b=reference_prefixes([0.075,0.25],2,20)
    assert a==b


def test_exhaustive_permutations():
    result=chebyshev_permutation_search(1,10,5)
    assert result['permutations']==math.factorial(5)
    h=QuadraticFunctionOptimizer(mu=1,L=10,N=5).chebyshev_sorted_steps()
    j=QuadraticFunctionVerifier(steps=h,mu=1,L=10,N=5).verified_anytime_score()
    assert result['J']<=j
    assert result['J']==pytest.approx(reference_prefixes(result['steps'],1,10)['anytime_score'])
