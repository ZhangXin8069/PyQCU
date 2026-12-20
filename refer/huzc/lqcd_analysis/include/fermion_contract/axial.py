import sympy
from sympy import symbols, Function, expand, Mul, Number, Symbol
from .sy_BldOperator import Sy_OpeQuark

import sys
lqcd_analysis = "/public/home/huzhch_p/application/lqcd_analysis/"
sys.path.append(lqcd_analysis) 
import include
from .sy_BldOperator import Bilinear, Pion_0



class a1_plus(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            mu:int=3,
        ) -> None:

        if   mu == 1: gm =14    #g5gx  AV1
        elif mu == 2: gm =13    #g5gy  AV2
        elif mu == 3: gm =11    #g5gz  AV3

        mul = Bilinear( l, mom, dagger, node,
            q1="u", q2="d",
            gm=gm,
            meson="a1+"
        )
        self._copy(mul)

class a1_minus(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            mu:int=3,
        ) -> None:


        if   mu == 1: gm =14    #g5gx  AV1
        elif mu == 2: gm =13    #g5gy  AV2
        elif mu == 3: gm =11    #g5gz  AV3

        mul = Bilinear( l, mom, dagger, node,
            q1="d", q2="u",
            gm=gm,
            meson="a1-"
        )
        self._copy(mul)
        self.deltaL = 2

class a1_0(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            mu:int=3,
        ) -> None:

        u = Bilinear( l, mom, dagger, node,
            q1="u", q2="u",
            gm=15,
            meson="Pion+"
        )
        d = Bilinear( l, mom, dagger, node,
            q1="d", q2="d",
            gm=15,
            meson="Pion+"
        )
        mul = (u-d)
        
        self._copy(mul)
        self.deltaL = 2

