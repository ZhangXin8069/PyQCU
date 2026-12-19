import sympy
from sympy import symbols, Function, expand, Mul, Number, Symbol,simplify

import sys
lqcd_analysis = "/public/home/huzhch_p/application/lqcd_analysis/"
sys.path.append(lqcd_analysis) 
import include


def print_dict_structure_with_types(d, indent=0):
    for key, value in d.items():
        print("  " * indent + f"{key}: ", end="")
        if isinstance(value, dict):
            print("dict")
            print_dict_structure_with_types(value, indent + 1)
        elif isinstance(value, (list, tuple, set)):
            # print(f"{type(value).__name__}[{len(value)}]")
            print(value)
            if value and isinstance(value[0], (dict, list, tuple, set)):  # 如果元素仍可递归
                print_dict_structure_with_types({f"[{i}]": v for i, v in enumerate(value)}, indent + 1)
        else:
            # print(type(value).__name__)  
            print(value)  








class Sy_OpeQuark:
    def __init__(self,
                 sy,
                 tensor:dir={},
                 gamma:dir={},
                 loc=[],
                 deltaL:int=0
                 ) -> None:
        self.symbols    = sy
        self.tensor_set = tensor
        self.gamma_set  = gamma
        self.loc        = loc
        self.deltaL     = deltaL

    def get_loc(self):     return self.loc
    def get_tensor(self):  return self.tensor_set
    def get_gamma(self):   return self.gamma_set
    def get_sy(self):      return self.symbols
    def show_operator(self):
        print("------------------------------------------------------")
        for k in self.tensor_set.keys(): 
            print(
                '||',k,'||:\n',
                '\tTensor:'
            )
            for k2 in self.tensor_set[k].keys():
                print('\t\t',k2,':',self.tensor_set[k][k2])
            print('\tGamma:',self.gamma_set[k])
            print("------------------------------------------------------")
        return None
    def show_MEs(self):
        print("------------------------------------------------------")
        print(self.symbols)
        print("------------------------------------------------------")
        return None




    def __add__(self, other):
        if not isinstance(other, Sy_OpeQuark):
            return NotImplemented
        s = expand( self.symbols + other.symbols)

        t = self.tensor_set.copy()
        g = self.gamma_set.copy()
        t.update( other.tensor_set )
        g.update( other.gamma_set )
        return Sy_OpeQuark(
            s,t,g,
            loc=self.loc + other.loc,
            deltaL=self.deltaL + other.deltaL
        )
    def __sub__(self, other):
        if not isinstance(other, Sy_OpeQuark):
            return NotImplemented
        # s = self.symbols - other.symbols
        s = expand( self.symbols - other.symbols)

        t = self.tensor_set.copy()
        g = self.gamma_set.copy()
        t.update( other.tensor_set )
        g.update( other.gamma_set )

        return Sy_OpeQuark(
            s,t,g,
            loc=self.loc + other.loc,
            deltaL=self.deltaL + other.deltaL
        )       


    def __mul__(self, other):
        t = self.tensor_set.copy()
        g = self.gamma_set.copy()

        if isinstance(other,Sy_OpeQuark):
            # s = self.symbols * other.symbols
            s =  self.symbols * other.symbols
            t.update( other.tensor_set )
            g.update( other.gamma_set )
            return Sy_OpeQuark(
                s,t,g,
                loc=self.loc + other.loc,
                deltaL=self.deltaL + other.deltaL
            )       
        elif (isinstance(other,float) or isinstance(other,int) or isinstance(other,complex) ):  
            # s = self.symbols * other
            s = expand( self.symbols * other)
            return Sy_OpeQuark(
                s,t,g,
                loc=self.loc ,
                deltaL=self.deltaL
            )       
        else: raise ValueError("Unsupported operand type(s) for *: 'Sy_OpeQuark' and '{}'".format(type(other)))

    def __rmul__(self, other):
        """Define other * self (called when the left operand does not support the operation)"""
        # Usually rmul and mul have the same logic (for commutative operations)
        return self.__mul__(other)

    def _copy(self, other):
        # """从另一个对象复制所有属性到当前对象"""
        for attr_name in dir(other):
            if not attr_name.startswith('__'):
                attr_value = getattr(other, attr_name)
                setattr(self, attr_name, attr_value)
    

class Bilinear(Sy_OpeQuark):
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

        if gm in [0,7,8,9,10,12]: eta_gm = +1     #?[0=I, 7=g5g4, 8=g4, 9=g1g4，10=g2g4，12=g3g4]
        else:                     eta_gm = -1

        if dagger:  self.symbols = eta_gm*symbols(f'A{q1}{l2}{q2}{l1}',    commutative=False)   
        else:       self.symbols =  symbols(f'A{q2}{l2}{q1}{l1}',    commutative=False)

        free_s       =  list(self.symbols.free_symbols )
        assert len(free_s) == 1
        key          =  str(free_s[0])

        _q1 = "u" if q1 in ["u","d"] else q1
        _q2 = "u" if q2 in ["u","d"] else q2

        if isosys:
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




# class Pion_plus(Sy_OpeQuark):
#     def __init__(
#             self,
#             l:int=0,
#             mom:list=[0,0,0],
#             dagger:int=0,
#             node:int=0,
#         ) -> None:
#         l1, l2 = l, l + 1
#         self.loc = [[l2,l1]]
#         if dagger: src2snk = "SRC"
#         else:      src2snk = "SNK"
#         self.symbols =  include.sy_pi_plus([l2,l1],dagger)
#         free_s       =  list(self.symbols.free_symbols )
#         assert len(free_s) == 1
#         key          =  str(free_s[0])
#         self.tensor_set = {
#             key:  
#                 {
#                     'hadron':     "pion+"+key,
#                     'TensorClass': "VDV",
#                     'src2snk':   src2snk,
#                     "mom":         mom,
#                     "node":        node
#                 }
#         } 
#         self.gamma_set  = {key:  [[l2,l1],15]         }
#         self.deltaL     = 2

class IsoMesonPlus(Sy_OpeQuark):
    def __init__(
            self,
            l:int,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            gm:int=15,
            src2snk:str="SRC"
        ) -> None:
        l1, l2 = l, l + 1
        self.loc = [[l2,l1]]

        self.symbols =  self.sybol([l2,l1],dagger)
        free_s       =  list(self.symbols.free_symbols )
        assert len(free_s) == 1
        key          =  str(free_s[0])
        self.tensor_set = {
            key:  
                {
                    # 'hadron':     "pion+",
                    'hadron':      f"IsoMesonPlus-gm{gm}-"+key,
                    'TensorClass': "VDV",
                    'src2snk':   src2snk,
                    "mom":         mom,
                    "node":        node
                }
        } 
        self.gamma_set  = {key:  [[l2,l1],gm] }
        self.deltaL     = 2

    def sybol(self,lbes:list,dagger:bool):
        assert len(lbes) == 2
        l1,l2 = lbes
        if dagger:  return  -symbols(f'Au{l1}d{l2}',    commutative=False)   
        else:       return   symbols(f'Ad{l1}u{l2}',    commutative=False)












class F1S(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0
        ) -> None:
        l1, l2 = l, l + 1
        self.loc = [[l2,l1]]
        if dagger: src2snk = "SRC"
        else:      src2snk = "SNK"
        self.symbols =  include.sy_f1S([l2,l1],dagger)
        free_s       =  list(self.symbols.free_symbols )
        assert len(free_s) == 1
        key          =  str(free_s[0])
        self.tensor_set = {
            key:  
                {
                    'hadron':     "f1S="+key,
                    'TensorClass': "VDV",
                    'src2snk':   src2snk,
                    "mom":         mom,
                    "node":        node
                }
        } 
        self.gamma_set  = {key:  [[l2,l1],11]         }
        self.deltaL     = 2

class F1(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            flavour:str="u",
            mu:int=3,
        ) -> None:
        l1, l2 = l, l + 1
        self.loc = [[l2,l1]]
        if dagger: src2snk = "SRC"
        else:      src2snk = "SNK"
        # self.symbols =  include.sy_f1S([l2,l1],dagger)
        self.symbols =  self.get_sympol([l2,l1],dagger,flavour)
        free_s       =  list(self.symbols.free_symbols )
        assert len(free_s) == 1
        key          =  str(free_s[0])

        if   mu == 1: gm =14    #g5gx  AV1
        elif mu == 2: gm =13    #g5gy  AV2
        elif mu == 3: gm =11    #g5gz  AV3
        else: raise ValueError("Invalid value for mu. Expected 1, 2, or 3.")

        self.tensor_set = {
            key:  
                {
                    'hadron':       f"f1-gm{gm}-"+key,
                    'TensorClass':   "VDV",
                    'src2snk':      src2snk,
                    "mom":          mom,
                    "node":         node
                }
        } 
        self.gamma_set  = {key:  [[l2,l1],gm]         }
        self.deltaL     = 2
    def get_sympol(self,lbes:list,dagger:bool,flavour):
        assert len(lbes) == 2
        l1,l2 = lbes
        f = flavour
        if dagger:  return  -symbols(f'A{f}{l1}{f}{l2}',    commutative=False)   
        else:       return   symbols(f'A{f}{l1}{f}{l2}',    commutative=False)




# Class
class F1Singlet(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            mu:int=3,
        ) -> None:



        _l = l
        mul       =  (1/3)**0.5 * F1(_l,mom,dagger,node,'u',mu=mu)
        _l = _l + 2
        mul       += (1/3)**0.5 * F1(_l,mom,dagger,node,'d',mu=mu)
        _l = _l + 2
        mul       += (1/3)**0.5 * F1(_l,mom,dagger,node,'s',mu=mu)
        _l = _l + 2
        self._copy(mul)

class F1SingletUDm2S(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            mu:int=3,
        ) -> None:

        _l = l
        mul       =  (1/6)**0.5 * F1(_l,mom,dagger,node,'u',mu=mu)
        _l = _l + 2
        mul       += (1/6)**0.5 * F1(_l,mom,dagger,node,'d',mu=mu)
        _l = _l + 2
        mul       -= (1/6)**0.5 * 2 * F1(_l,mom,dagger,node,'s',mu=mu)
        _l = _l + 2
        self._copy(mul)
 

   

# class F1(Sy_OpeQuark):
#     def __init__(
#             self,
#             l:int=0,
#             mom:list=[0,0,0],
#             dagger:int=0,
#             node:int=0,
#             mu:int=3,
#         ) -> None:

#         _l = l
#         mul       =  (1/3)**0.5 * F1(_l,mom,dagger,node,'u')
#         _l = _l + 2
#         mul       += (1/3)**0.5 * F1(_l,mom,dagger,node,'d')
#         _l = _l + 2
#         mul       += (1/3)**0.5 * F1(_l,mom,dagger,node,'s')
#         _l = _l + 2
#         self._copy(mul)
   

















class Pion_0(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            isosys:bool=True,
            gm:int=15,
        ) -> None:

        src2snk = "SRC" if dagger else "SNK"

        if isosys: 
            l1, l2 = l, l + 1
            self.loc = [[l2,l1]]
            self.symbols =  include.sy_pi0([l2,l1],dagger,isosys)
            free_s       =  list( self.symbols.free_symbols )
            key          =  str(free_s[0])
            self.tensor_set = {key:  
                {
                    'hadron':      "pion0="+key,
                    'TensorClass': "VDV",
                    'src2snk':      src2snk,
                    "mom":          mom,
                    "node":         node
                }
            } 
            self.gamma_set  = {key:  [[l2,l1],gm]         }
            self.deltaL     = 2
        else:      
            l1,l2,l3,l4  =  l, l + 1, l+2,l+3 
            self.loc = [[l4,l3],[l2,l1]]
            # self.symbols =  include.sy_pi0([l4,l3,l2,l1],dagger,isosys)
            self.symbols =  include.sy_pi0([l2,l1,l4,l3],dagger,isosys)
            free_s       =  list( self.symbols.free_symbols )
            key          =  str(free_s[0])
            self.tensor_set = {key:  
                {
                    'hadron':      "pion0="+key,
                    'TensorClass': "VDV",
                    'src2snk':     src2snk,
                    "mom":         mom,
                    "node":        node
                }
            } 
            self.gamma_set  = {key:  [[l2,l1],gm]         }

            key          =  str(free_s[1])
            self.tensor_set.update(
                { 
                    key:
                    {
                        'hadron':      "pion0"+key,
                        'TensorClass': "VDV",
                        'src2snk':     src2snk,
                        "mom":         mom,
                        "node":        node
                    }
                }
            )
            self.gamma_set.update({key:  [[l4,l3],gm] })
            self.deltaL     = 4

class IsoMeson(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            gMN:int=15
            # isosys:bool=True
        ) -> None:

        src2snk = "SRC" if dagger else "SNK"

        l1, l2       = l, l + 1
        self.loc     = [[l2,l1]]
        self.symbols =  include.sy_pi0([l2,l1],dagger,True)
        free_s       =  list( self.symbols.free_symbols )
        key          =  str(free_s[0])
        self.tensor_set = {key:  
            {
                'hadron':      "IsoMeson-"+str(gMN)+'-'+key,
                'TensorClass': "VDV",
                'src2snk':      src2snk,
                "mom":          mom,
                "node":         node,
            }
        } 
        self.gamma_set  = {key:  [[l2,l1], gMN]         }

        self.deltaL     = 2

class IsoMeson_v2(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            gMN:int=15
            # isosys:bool=True
        ) -> None:

        src2snk = "SRC" if dagger else "SNK"

        l1, l2,l3,l4       = l, l + 1,l+2,l+3
        self.loc     = [[l2,l1]]
        self.symbols =  include.sy_pi0([l2,l1],dagger,True)
        free_s       =  list( self.symbols.free_symbols )
        key          =  str(free_s[0])
        self.tensor_set = {key:  
            {
                'hadron':      "IsoMeson-"+str(gMN)+'-'+key,
                'TensorClass': "VDV",
                'src2snk':      src2snk,
                "mom":          mom,
                "node":         node,
            }
        } 
        self.gamma_set  = {key:  [[l2,l1], gMN]         }

        # key =  str(free_s[1])
        # self.tensor_set.update(
        #     {key:  
        #         {
        #             'hadron':      "IsoMeson-"+str(gMN)+'-'+key,
        #             'TensorClass': "VDV",
        #             'src2snk':      src2snk,
        #             "mom":          mom,
        #             "node":         node,
        #         }
        #     } 
        # )
        # self.gamma_set.update( {key:  [[l2,l1], gMN]})

        self.deltaL     = 2






class Proton(Sy_OpeQuark):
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
        self.symbols =  include.sy_proton([l3,l2,l1],dagger)
        free_s       =  list(self.symbols.free_symbols )
        assert len(free_s) == 1
        key          =  str(free_s[0])
        self.tensor_set = {key:  
            {
                'hadron':       "Proton="+key,
                'TensorClass':  "VVV",
                'src2snk':      src2snk,
                "mom":           mom,
                "node":          node
            }
        } 
        if dagger:  self.gamma_set  = {key:  [[l3,l2],5]   }
        else:       self.gamma_set  = {key:  [[l2,l1],5]   }
        self.deltaL     = 3

class Neutron(Proton):
    def __init__(self, l: int = 0, mom: list = [0, 0, 0], dagger: int = 0, node: int = 0) -> None:
        # super().__init__(l, mom, dagger, node)
        
        # updata "symbols" and "hadron"
        l1, l2, l3   =  l, l + 1, l + 2
        self.loc     =  [[l3, l2, l1]]
        self.symbols = include.sy_neutron([l3, l2, l1], dagger)
        free_s       =  list(self.symbols.free_symbols )
        assert len(free_s) == 1
        key          =  str(free_s[0])

        if dagger: src2snk = "SRC"
        else:      src2snk = "SNK"

        self.tensor_set = {key:  
            {
                'hadron':       "Neutron="+key,
                'TensorClass':  "VVV",
                'src2snk':      src2snk,
                "mom":           mom,
                "node":          node
            }
        } 

        if dagger:  self.gamma_set  = {key:  [[l3,l2],5]   }
        else:       self.gamma_set  = {key:  [[l2,l1],5]   }
        self.deltaL     = 3

 



class ProntonPi0_Pwave_single(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom: list=[0,0,1],
            dagger:int=0,
            node:int=0,
            isosys: bool=True
        ) -> None:
        anti_mom = [-p for p in mom]
        if dagger:
            proton  =  Proton(l,mom,dagger,node)
            pi0     =  Pion_0(l+proton.deltaL,anti_mom,dagger,node,isosys)
            mul     =  pi0 * proton
            self._copy(mul)
        else:
            pi0     =  Pion_0(l,anti_mom,dagger,node,isosys)
            proton  =  Proton(l+pi0.deltaL,mom,dagger,node)
            mul     =  proton*pi0
            self._copy(mul)

class Protonf1S_Swave(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            dagger:int=0,
            node:int=0,
            isosys: bool=True
        ) -> None:
        if dagger:
            proton  =  Proton(l,mom=[0,0,0],dagger=1,node=node)
            l = l + proton.deltaL
            f1      =  F1S(l=l,mom=[0,0,0],dagger=1,node=node)
            mul     =  f1 * proton
            self._copy(mul)
        else:
            proton  =  Proton(l,mom=[0,0,0],dagger=0,node=node)
            l = l + proton.deltaL
            f1      =  F1S(l=l, mom=[0,0,0],dagger=0,node=node)
            mul     =  proton*f1
            self._copy(mul)







class ProntonPi0_Pwave_PzRep(Sy_OpeQuark):
     def __init__(
            self,
            l:     int=0,
            _mom:  int=0,
            dagger:int=0,
            node:  int=0,
            isosys: bool=True
        ) -> None:

            pa    =  [dagger,node,isosys]
            ope   =  ProntonPi0_Pwave_single(l,[0,0,_mom],*pa) 
            _l    =  l + ope.deltaL
            ope  += -1*ProntonPi0_Pwave_single(_l,[0,0,-_mom],*pa) 
            self._copy(ope)

class ProntonPi0_Pwave(Sy_OpeQuark):
    def __init__(
            self,
            l:     int=0,
            _mom:  int=0,
            dagger:int=0,
            node:  int=0,
            isosys: bool=True
        ) -> None:

        pa    =  [dagger,node,isosys]

        #**  x-dir **#
        ope   =  ProntonPi0_Pwave_single(l,[_mom,0,0],*pa) 
        _l    =  l + ope.deltaL
        ope  += -1*ProntonPi0_Pwave_single(_l,[-_mom,0,0],*pa) 
        _l    =  l + ope.deltaL
        #**  y-dir **#
        if dagger:
            ope  +=  1j * ProntonPi0_Pwave_single(_l,[0,_mom,0],*pa)
            _l    =  l + ope.deltaL
            ope  += -1j * ProntonPi0_Pwave_single(_l,[0,-_mom,0],*pa) 
            _l    =  l + ope.deltaL
        else:
            ope  += -1j * ProntonPi0_Pwave_single(_l,[0,_mom,0],*pa)
            _l    =  l + ope.deltaL
            ope  +=  1j * ProntonPi0_Pwave_single(_l,[0,-_mom,0],*pa) 
            _l    =  l + ope.deltaL
        #**  z-dir **#
        ope  +=  ProntonPi0_Pwave_single(_l,[0,0,_mom],*pa) 
        _l    =  l + ope.deltaL
        ope  += -1*ProntonPi0_Pwave_single(_l,[0,0,-_mom],*pa) 

        self._copy(ope)


# class ProntonPi0_Pwave(Sy_OpeQuark):
#      def __init__(
#             self,
#             l:     int=0,
#             _mom:  int=0,
#             dagger:int=0,
#             node:  int=0,
#             isosys: bool=True
#         ) -> None:

#             pa    =  [dagger,node,isosys]

#             #?  x-dir
#             ope   =  ProntonPi0_Pwave_single(l,[_mom,0,0],*pa) 
#             _l    =  l + ope.deltaL
#             ope  += -1*ProntonPi0_Pwave_single(_l,[-_mom,0,0],*pa) 
#             _l    =  l + ope.deltaL
#             #?  y-dir
#             ope  += -1j * ProntonPi0_Pwave_single(_l,[0,_mom,0],*pa) 
#             _l    =  l + ope.deltaL
#             ope  +=  1j * ProntonPi0_Pwave_single(_l,[0,-_mom,0],*pa) 
#             _l    =  l + ope.deltaL
#             #?  z-dir
#             ope  +=  ProntonPi0_Pwave_single(_l,[0,0,_mom],*pa) 
#             _l    =  l + ope.deltaL
#             ope  += -1*ProntonPi0_Pwave_single(_l,[0,0,-_mom],*pa) 
#             _l    =  l + ope.deltaL

#             self._copy(ope)


class cur_isovector(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            isosys:bool=True,
            gm:int=8
        ) -> None:

        if isosys:
            src2snk = "SRC" if dagger else "SNK"

            l1, l2 = l, l + 1
            self.loc = [[l2,l1]]
            # self.symbols =  include.sy_pi0([l2,l1],dagger,isosys)
            self.symbols = (symbols(f'Au{l2}u{l1}', commutative=False) - symbols(f'Ad{l2}d{l1}',    commutative=False))
            # free_s       =  list( self.symbols.free_symbols )
            # key          =  str(free_s[0])
            key            = f"Au{l2}u{l1}"
            self.tensor_set = {key:  
                {
                    'hadron':      f"iso-cur-gm{gm}_[Au{l2}u{l1}-Ad{l2}d{l1}]",
                    'TensorClass': "VDV",
                    'src2snk':      src2snk,
                    "mom":          mom,
                    "node":         node
                }
            } 
            self.gamma_set  = {key:  [[l2,l1],gm]}
            self.deltaL     = 2
        else:
            src2snk = "SRC" if dagger else "SNK"

            l1, l2, l3 , l4 = l, l + 1, l+2,l+3
            self.loc = [[l2,l1],[l4,l3]]
            # self.symbols =  include.sy_pi0([l2,l1],dagger,isosys)
            self.symbols = (symbols(f'Au{l2}u{l1}', commutative=False) - symbols(f'Ad{l4}d{l3}',    commutative=False))
            key            = f"Au{l2}u{l1}"

            free_s       =  list( self.symbols.free_symbols )
            self.tensor_set = {  }
            self.gamma_set  = {  }
            # for k in free_s:
            key = f'Au{l2}u{l1}'
            self.tensor_set.update( {
                    key:  
                        {
                            'hadron':      f"iso-cur-gm{gm}",
                            'TensorClass': "VDV",
                            'src2snk':      src2snk,
                            "mom":          mom,
                            "node":         node
                        }
                    } 
                )
            self.gamma_set.update({key:  [[l2,l1],gm]})
            key = f'Ad{l4}d{l3}'
            self.tensor_set.update( {
                    key:  
                        {
                            'hadron':      f"iso-cur-gm{gm}",
                            'TensorClass': "VDV",
                            'src2snk':      src2snk,
                            "mom":          mom,
                            "node":         node
                        }
                    } 
                )
            self.gamma_set.update({key:  [[l4,l3],gm]})
            self.deltaL     = 4



class Cur_barqq(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            isosys:bool=True,
            gm:int=8,
            quark:str='s'
        ) -> None:

            src2snk = "SRC" if dagger else "SNK"

            l1, l2 = l, l + 1
            self.loc = [[l2,l1]]
            # self.symbols =  include.sy_pi0([l2,l1],dagger,isosys)
            self.symbols = (symbols(f'A{quark}{l2}{quark}{l1}', commutative=False) )
            # free_s       =  list( self.symbols.free_symbols )
            # key          =  str(free_s[0])
            key            = f"A{quark}{l2}{quark}{l1}"
            self.tensor_set = {key:  
                {
                    'hadron':      f"Bilinely_cur-gm{gm}-{key}",
                    'TensorClass': "VDV",
                    'src2snk':      src2snk,
                    "mom":          mom,
                    "node":         node
                }
            } 
            self.gamma_set  = {key:  [[l2,l1],gm]}
            self.deltaL     = 2








class cur_isovector_NucME(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            isosys:bool=True,
        ) -> None:

        src2snk = "SRC" if dagger else "SNK"
        
        gmlist = [0,8,14,13,11,6,5,3]
        mul = None
        for gm in gmlist:
            if mul is None:  
                mul = cur_isovector(l,mom,dagger,node,True,gm)
            else:
                mul = mul  +  cur_isovector(l,mom,dagger,node,True,gm)
            l += 2
        self._copy(mul)



class Qbarq(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            gm:int=8,
            quark:str='u'
        ) -> None:

            src2snk = "SRC" if dagger else "SNK"

            l1, l2 = l, l + 1
            self.loc = [[l2,l1]]
            self.symbols = (symbols(f'A{quark}{l2}{quark}{l1}', commutative=False) )
            key            = f"A{quark}{l2}{quark}{l1}"
            self.tensor_set = {key:  
                {
                    'hadron':      f"qbarq-gm{gm}"+key,
                    'TensorClass': "VDV",
                    'src2snk':      src2snk,
                    "mom":          mom,
                    "node":         node
                }
            } 
            self.gamma_set  = {key:  [[l2,l1],gm]}
            self.deltaL     = 2

class PhiSinglet(Sy_OpeQuark):
    def __init__(
            self,
            l:int=0,
            mom:list=[0,0,0],
            dagger:int=0,
            node:int=0,
            mu:int = 3
        ) -> None:

        if mu == 1: gm = 1
        if mu == 2: gm = 2
        if mu == 3: gm = 4

        _l = l
        mul       =  (1/3)**0.5 * Qbarq(_l,mom,dagger,node,gm=gm,quark='u',)
        _l = _l + 2
        mul       += (1/3)**0.5 * Qbarq(_l,mom,dagger,node,gm=gm,quark='d')
        _l = _l + 2
        mul       += (1/3)**0.5 * Qbarq(_l,mom,dagger,node,gm=gm,quark='s')
        _l = _l + 2
        self._copy(mul)



