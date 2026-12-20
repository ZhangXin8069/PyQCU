from .sy_BldOperator import Sy_OpeQuark
from sympy import symbols, Function, expand, Mul, Number, Symbol






class Proton(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            isosym:bool=True
        ) -> None:
        l1, l2, l3 = l, l + 1, l + 2
        self.loc  = [[l3,l2,l1]]
        if dagger: src2snk = "SRC"
        else:      src2snk = "SNK"

        if dagger:    self.symbols = -1*symbols(f'Au{l3}Ad{l2}Au{l1}',commutative=False)  
        else:         self.symbols =    symbols( f'u{l3}u{l2}d{l1}',  commutative=False)

        free_s       =  list(self.symbols.free_symbols )
        assert len(free_s) == 1

        if isosym: 
            if dagger:  key = f'Au{l3}Au{l2}Au{l1}'
            else:       key = f'u{l3}u{l2}u{l1}'
        else:   
            free_s  =  list( self.symbols.free_symbols )
            key     =  str(free_s[0])
        self.tensor_set = {key:  
            {
                'hadron':       "Proton="+key,
                'TensorClass':  "VVV",
                'src2snk':      src2snk,
                "mom":           mom,
                "node":          node
            }
        } 
        if dagger:  self.gamma_set  = { key:  [[l3,l2],5] }
        else:       self.gamma_set  = { key:  [[l2,l1],5] }
        self.deltaL     = 3

class Neutron(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            isosym:bool=True
        ) -> None:
        l1, l2, l3 = l, l + 1, l + 2
        self.loc  = [[l3,l2,l1]]
        if dagger: src2snk = "SRC"
        else:      src2snk = "SNK"

        if dagger:    self.symbols = -1*symbols(f'Ad{l3}Au{l2}Ad{l1}',commutative=False)  
        else:         self.symbols =    symbols( f'd{l3}d{l2}u{l1}',  commutative=False)

        free_s       =  list(self.symbols.free_symbols )
        assert len(free_s) == 1


        if isosym: 
            if dagger:  key = f'Au{l3}Au{l2}Au{l1}'
            else:       key = f'u{l3}u{l2}u{l1}'
        else:   
            key = str(free_s[0])
        self.tensor_set = {key:  
            {
                'hadron':       "Xi0="+key,
                'TensorClass':  "VVV",
                'src2snk':      src2snk,
                "mom":           mom,
                "node":          node
            }
        } 
        if dagger:  self.gamma_set  = { key:  [[l3,l2],5] }
        else:       self.gamma_set  = { key:  [[l2,l1],5] }
        self.deltaL     = 3






class Xi0(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0
        ) -> None:
        l1, l2, l3 = l, l + 1, l + 2
        self.loc  = [[l3,l2,l1]]
        if dagger: src2snk = "SRC"
        else:      src2snk = "SNK"

        if dagger:    self.symbols =   -symbols(f'As{l3}Au{l2}As{l1}',commutative=False)  
        else:         self.symbols =    symbols( f's{l3}s{l2}u{l1}',  commutative=False)

        free_s       =  list(self.symbols.free_symbols )
        assert len(free_s) == 1
        key          =  str(free_s[0])
        self.tensor_set = {key:  
            {
                'hadron':       "Xi0="+key,
                'TensorClass':  "VVV",
                'src2snk':      src2snk,
                "mom":           mom,
                "node":          node
            }
        } 
        if dagger:  self.gamma_set  = { key:  [[l3,l2],5] }
        else:       self.gamma_set  = { key:  [[l2,l1],5] }
        self.deltaL     = 3
class Xi_minus(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0
        ) -> None:
        l1, l2, l3 = l, l + 1, l + 2
        self.loc  = [[l3,l2,l1]]
        if dagger: src2snk = "SRC"
        else:      src2snk = "SNK"

        if dagger:    self.symbols =   -symbols(f'As{l3}Ad{l2}As{l1}',commutative=False)  
        else:         self.symbols =    symbols( f's{l3}s{l2}d{l1}',  commutative=False)


        free_s       =  list(self.symbols.free_symbols )
        assert len(free_s) == 1
        key          =  str(free_s[0])
        self.tensor_set = {key:  
            {
                'hadron':       "Xi-="+key,
                'TensorClass':  "VVV",
                'src2snk':      src2snk,
                "mom":           mom,
                "node":          node
            }
        } 
        if dagger:  self.gamma_set  = {key:  [[l3,l2],5]   }
        else:       self.gamma_set  = {key:  [[l2,l1],5]   }
        self.deltaL     = 3

class Sigma_plus(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0
        ) -> None:
        l1, l2, l3 = l, l + 1, l + 2
        self.loc  = [[l3,l2,l1]]
        if dagger: src2snk = "SRC"
        else:      src2snk = "SNK"

        if dagger:    self.symbols = -1*symbols(f'Au{l3}As{l2}Au{l1}',commutative=False)  
        else:         self.symbols =    symbols( f'u{l3}u{l2}s{l1}',  commutative=False)


        free_s       =  list(self.symbols.free_symbols )
        assert len(free_s) == 1
        key          =  str(free_s[0])
        self.tensor_set = {key:  
            {
                'hadron':       "Sigma+="+key,
                'TensorClass':  "VVV",
                'src2snk':      src2snk,
                "mom":           mom,
                "node":          node
            }
        } 
        if dagger:  self.gamma_set  = {key:  [[l3,l2],5]   }
        else:       self.gamma_set  = {key:  [[l2,l1],5]   }
        self.deltaL     = 3


















