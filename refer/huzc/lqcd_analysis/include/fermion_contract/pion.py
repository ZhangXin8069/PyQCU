import sympy
from sympy import symbols, Function, expand, Mul, Number, Symbol
from .sy_BldOperator import Sy_OpeQuark

import sys
lqcd_analysis = "/public/home/huzhch_p/application/lqcd_analysis/"
sys.path.append(lqcd_analysis) 
import include

class G5bilinear(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            q1:str="u",
            q2:str="u",
            gm:str=15,
            meson:str="bilinear",
            isosys:bool=True
        ) -> None:
        l1, l2 = l, l + 1
        self.loc = [[l2,l1]]
        if dagger: src2snk = "SRC"
        else:      src2snk = "SNK"

        if dagger:  self.symbols = -symbols(f'A{q1}{l2}{q2}{l1}',    commutative=False)   
        else:       self.symbols =  symbols(f'A{q2}{l2}{q1}{l1}',    commutative=False)

        free_s       =  list(self.symbols.free_symbols )
        assert len(free_s) == 1
        key          =  str(free_s[0])


        if isosys:
            _q1 = "u" if q1 in ["u","d"] else q1
            _q2 = "u" if q2 in ["u","d"] else q2
            if dagger:  key = f'A{_q1}{l2}{_q2}{l1}'
            else:       key = f'A{_q2}{l2}{_q1}{l1}'

        self.tensor_set = {
            key:  
                {
                    'hadron':     meson+"-"+key,
                    'TensorClass': "VDV",
                    'src2snk':   src2snk,
                    "mom":         mom,
                    "node":        node
                }
        } 
        self.gamma_set  = { key:  [[l2,l1],gm] }
        self.deltaL     = 2

class PionPlus(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            isosys:bool=True
        ) -> None:

        mul = G5bilinear( l, mom, dagger, node,
            q1="u", q2="d",
            gm=15,
            meson="Pion+",isosys=isosys
        )
        self._copy(mul)

class PionMinus(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
        ) -> None:
        mul = G5bilinear( l, mom, dagger, node,
            q1="d", q2="u",
            gm=15,
            meson="Pion-"
        )
        self._copy(mul)
        self.deltaL = 2

class Pion0(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
        ) -> None:

        u = G5bilinear( l, mom, dagger, node,
            q1="u", q2="u",
            gm=15,
            meson="Pion+"
        )
        d = G5bilinear( l, mom, dagger, node,
            q1="d", q2="d",
            gm=15,
            meson="Pion+"
        )
        mul = 0.5**0.5*(u-d)
        
        self._copy(mul)
        self.deltaL = 2



def sy_eta_1(lbes:list,dagger:bool):
    assert len(lbes) == 2
    # l1,l2,l3, = lbes
    _l = l
    mul       =  (1/6)**0.5 * F1(_l,mom,dagger,node,'u',mu=mu)
    _l = _l + 2
    mul       += (1/6)**0.5 * F1(_l,mom,dagger,node,'d',mu=mu)
    _l = _l + 2
    mul       -= (1/6)**0.5 * 2 * F1(_l,mom,dagger,node,'s',mu=mu)
    _l = _l + 2
    self._copy(mul)

    if dagger:  return  -symbols(f'Au{l1}u{l2}+Ad{l3}d{l4}+As{l5}s{l6}',    commutative=False)   
    else:       return   symbols(f'Au{l1}u{l2}+Ad{l1}d{l2}',    commutative=False)
def sy_eta_8(lbes:list,dagger:bool):
    assert len(lbes) == 2
    l1,l2 = lbes
    if dagger:  return  -symbols(f'Au{l1}u{l2}-Ad{l1}d{l2}',    commutative=False)   
    else:       return   symbols(f'Au{l1}u{l2}-Ad{l1}d{l2}',    commutative=False)


class PiPi_I0_Swave(Sy_OpeQuark):
    """Two-pion operator, s-wave, I=0 channel.

    |pipi, I=0> = 1/sqrt(3) * (pi^+ pi^- - pi^0 pi^0 + pi^- pi^+)

    pi^+  = dbar g5 u,   pi^-  = ubar g5 d
    pi^0  = (ubar g5 u - dbar g5 d) / sqrt(2)

    Each bilinear carries gm=15 (gamma_5).

    Dagger conjugation: (AB)^dag = B^dag A^dag is enforced explicitly.
    When dagger=1, the product order of each bilinear pair is reversed.
    """
    def __init__(
            self,
            l: int = 0,
            mom: list = [0, 0, 0],
            dagger: int = 0,
            node: int = 0,
        ) -> None:

        _l = l
        _c = (1/3)**0.5
        dg = dagger

        # ---- Term 1: pi^- pi^+  (sink) / (pi^+)^dag (pi^-)^dag = (pi^- pi^+)^dag (source) ----
        #   G5bilinear(q1="d",q2="u") = pi^-,  G5bilinear(q1="u",q2="d") = pi^+
        _l = l
        pi_m = PionMinus(_l, mom, dg, node)
        _l += 2
        pi_p = PionPlus(_l, mom, dg, node)
        mul = _c * (pi_p * pi_m if dg else pi_m * pi_p)

        # ---- Term 2: - pi^0 pi^0 ----
        #   Pion_0(isosys=False) = (ubar g5 u - dbar g5 d) / sqrt(2)
        #   Product handled by Sy_OpeQuark.__mul__, auto-expands to 4 bilinear terms.
        _l = l
        pi0_a = Pion0(_l, mom, dg, node)
        _l += 2
        pi0_b = Pion0(_l, mom, dg, node)
        mul += -_c * (pi0_b * pi0_a if dg else pi0_a * pi0_b)

        # ---- Term 3: pi^+ pi^-  (sink) / (pi^-)^dag (pi^+)^dag = (pi^+ pi^-)^dag (source) ----
        _l = l
        pi_p2 = PionPlus(_l, mom, dg, node)
        _l += 2
        pi_m2 = PionMinus(_l, mom, dg, node)
        mul += _c * (pi_m2 * pi_p2 if dg else pi_p2 * pi_m2)

        self._copy(mul)
        self.deltaL = 4













