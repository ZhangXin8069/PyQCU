import sympy
from sympy import symbols, Function, expand, Mul, Number, Symbol
from .sy_BldOperator import Sy_OpeQuark

import sys
lqcd_analysis = "/public/home/huzhch_p/application/lqcd_analysis/"
sys.path.append(lqcd_analysis) 
import include


def sy_kaon_plus(lbes:list,dagger:bool):
    assert len(lbes) == 2
    l1,l2 = lbes
    if dagger:  return  -symbols(f'Au{l1}s{l2}',    commutative=False)   
    else:       return   symbols(f'As{l1}u{l2}',    commutative=False)

def sy_kaon_minus(lbes:list,dagger:bool):
    assert len(lbes) == 2
    l1,l2 = lbes
    if dagger:  return  -symbols(f'As{l1}u{l2}',    commutative=False)   
    else:       return   symbols(f'Au{l1}s{l2}',    commutative=False)

def sy_kaon_0(lbes:list,dagger:bool):
    assert len(lbes) == 2
    l1,l2 = lbes
    if dagger:  return  -symbols(f'Ad{l1}s{l2}',    commutative=False)   
    else:       return   symbols(f'As{l1}d{l2}',    commutative=False)

def sy_kaon_0bar(lbes:list,dagger:bool):
    assert len(lbes) == 2
    l1,l2 = lbes
    if dagger:  return  -symbols(f'As{l1}d{l2}',    commutative=False)   
    else:       return   symbols(f'Ad{l1}s{l2}',    commutative=False)




class Kaon_plus(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
        ) -> None:
        """
            K^+ = Au \Gamma5 s 
        """

        l1, l2 = l, l + 1
        self.loc = [[l2,l1]]
        if dagger: src2snk = "SRC"
        else:      src2snk = "SNK"
        gm = 15

        self.symbols =  sy_kaon_plus([l2,l1],dagger)
        free_s       =  list(self.symbols.free_symbols )
        assert len(free_s) == 1
        key          =  str(free_s[0])
        self.tensor_set = {
            key:  
                {
                    'hadron':     f"Kaon+-gm{gm}-"+key,
                    'TensorClass': "VDV",
                    'src2snk':   src2snk,
                    "mom":         mom,
                    "node":        node
                }
        } 
        self.gamma_set  = {key:  [[l2,l1],15]         }
        self.deltaL     = 2

class KaonStar_plus(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            mu:int=0
        ) -> None:
        """
            K^* = Au \Gamma^i s 
        """

        if mu == 1: gm = 1
        if mu == 2: gm = 2
        if mu == 3: gm = 4

        l1, l2 = l, l + 1
        self.loc = [[l2,l1]]
        if dagger: src2snk = "SRC"
        else:      src2snk = "SNK"

        self.symbols =  sy_kaon_plus([l2,l1],dagger)
        free_s       =  list(self.symbols.free_symbols )
        assert len(free_s) == 1
        key          =  str(free_s[0])
        self.tensor_set = {
            key:  
                {
                    'hadron':     f"KaonStar+-gm{gm}-"+key,
                    'TensorClass': "VDV",
                    'src2snk':   src2snk,
                    "mom":         mom,
                    "node":        node
                }
        } 
        self.gamma_set  = {key:  [[l2,l1],gm]         }
        self.deltaL     = 2

class Kaon_minus(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
        ) -> None:
        """
            K^- = As \Gamma5 u
        """

        l1, l2 = l, l + 1
        self.loc = [[l2,l1]]
        if dagger: src2snk = "SRC"
        else:      src2snk = "SNK"

        self.symbols =  sy_kaon_minus([l2,l1],dagger)
        free_s       =  list(self.symbols.free_symbols )
        assert len(free_s) == 1
        key          =  str(free_s[0])
        self.tensor_set = {
            key:  
                {
                    'hadron':     "Kaon-"+key,
                    'TensorClass': "VDV",
                    'src2snk':    src2snk,
                    "mom":         mom,
                    "node":        node
                }
        } 
        self.gamma_set  = {key:  [[l2,l1],15] }
        self.deltaL     = 2

class KaonStar_minus(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            mu:int=0
        ) -> None:
        """
            K^* = As \Gamma^i u 
        """

        if mu == 1: gm = 1
        if mu == 2: gm = 2
        if mu == 3: gm = 4

        l1, l2   = l, l + 1
        self.loc = [[l2,l1]]
        if dagger: src2snk = "SRC"
        else:      src2snk = "SNK"

        self.symbols       =  sy_kaon_minus([l2,l1], dagger)
        free_s             =  list(self.symbols.free_symbols )
        assert len(free_s) == 1
        key                =  str(free_s[0])
        self.tensor_set    = {
            key:  
                {
                    'hadron':     f"KaonStar--gm{gm}-"+key,
                    'TensorClass': "VDV",
                    'src2snk':   src2snk,
                    "mom":         mom,
                    "node":        node
                }
        } 
        self.gamma_set  = {key: [[l2,l1],gm] }
        self.deltaL     = 2



class Kaon_0(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
        ) -> None:
        """
            K^0 = As \Gamma5 d ,  K^0bar = -Ad \Gamma5 s
        """

        l1, l2 = l, l + 1
        self.loc = [[l2,l1]]
        if dagger: src2snk = "SRC"
        else:      src2snk = "SNK"
        gm = 15

        self.symbols =  sy_kaon_0([l2,l1],dagger)
        free_s       =  list(self.symbols.free_symbols )
        assert len(free_s) == 1
        key          =  str(free_s[0])
        self.tensor_set = {
            key:  
                {
                    'hadron':     f"Kaon0-gm{gm}-"+key,
                    'TensorClass': "VDV",
                    'src2snk':   src2snk,
                    "mom":         mom,
                    "node":        node
                }
        } 
        self.gamma_set  = {key:  [[l2,l1],15]         }
        self.deltaL     = 2

class Kaon_0bar(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
        ) -> None:
        """
            K^0 = As \Gamma5 d ,  K^0bar = -Ad \Gamma5 s
        """

        l1, l2 = l, l + 1
        self.loc = [[l2,l1]]
        if dagger: src2snk = "SRC"
        else:      src2snk = "SNK"
        gm = 15

        self.symbols =  sy_kaon_0bar([l2,l1],dagger)
        free_s       =  list(self.symbols.free_symbols )
        assert len(free_s) == 1
        key          =  str(free_s[0])
        self.tensor_set = {
            key:  
                {
                    'hadron':     f"Kaon0bar-gm{gm}-"+key,
                    'TensorClass': "VDV",
                    'src2snk':   src2snk,
                    "mom":         mom,
                    "node":        node
                }
        } 
        self.gamma_set  = {key:  [[l2,l1],15]         }
        self.deltaL     = 2






class KaonStar_0(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            mu:int=0
        ) -> None:
        """
            K^* = Au \Gamma^i s 
        """

        if mu == 1: gm = 1
        if mu == 2: gm = 2
        if mu == 3: gm = 4

        l1, l2 = l, l + 1
        self.loc = [[l2,l1]]
        if dagger: src2snk = "SRC"
        else:      src2snk = "SNK"

        self.symbols =  sy_kaon_0([l2,l1],dagger)
        free_s       =  list(self.symbols.free_symbols )
        assert len(free_s) == 1
        key          =  str(free_s[0])
        self.tensor_set = {
            key:  
                {
                    'hadron':     f"KaonStar0-gm{gm}-"+key,
                    'TensorClass': "VDV",
                    'src2snk':   src2snk,
                    "mom":         mom,
                    "node":        node
                }
        } 
        self.gamma_set  = {key:  [[l2,l1],gm]         }
        self.deltaL     = 2


class KaonStar_0bar(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            mu:int=0
        ) -> None:
        """
            K^* = Au \Gamma^i s 
        """

        if mu == 1: gm = 1
        if mu == 2: gm = 2
        if mu == 3: gm = 4

        l1, l2 = l, l + 1
        self.loc = [[l2,l1]]
        if dagger: src2snk = "SRC"
        else:      src2snk = "SNK"

        self.symbols =  sy_kaon_0bar([l2,l1],dagger)
        free_s       =  list(self.symbols.free_symbols )
        assert len(free_s) == 1
        key          =  str(free_s[0])
        self.tensor_set = {
            key:  
                {
                    'hadron':     f"KaonStar0bar-gm{gm}-"+key,
                    'TensorClass': "VDV",
                    'src2snk':   src2snk,
                    "mom":         mom,
                    "node":        node
                }
        } 
        self.gamma_set  = {key:  [[l2,l1],gm]         }
        self.deltaL     = 2









