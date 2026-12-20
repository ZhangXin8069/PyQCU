import sympy
from sympy import symbols, Function, expand, Mul, Number, Symbol

import sys
lqcd_analysis = "/home/wsl/application/lqcd_analysis/"
sys.path.append(lqcd_analysis) 
import include


pi_plus    =  (symbols('Ad1u2', commutative=False) )
pi_manis   =  (symbols('Au3d4', commutative=False) )
localization =  [ [1,2],[3,4]  ]
c2 = pi_manis * pi_plus  

matrix = include.ME_QCD(c2,local_union=localization)
matrix.expand_product()
matrix.gene_Feyn()
matrix.show_feynman_figure()
matrix.collect_components()
del matrix


pi0        =    (symbols('Au1u2', commutative=False) -  symbols('Ad1d2', commutative=False))/(2**0.5)     
pi0_dagger =    (symbols('Au3u4', commutative=False) -  symbols('Ad3d4', commutative=False))/(2**0.5)   
localization =  [ [1,2],[3,4]  ]
c2 = pi0*pi0_dagger

matrix = include.ME_QCD(c2,local_union=localization)
matrix.expand_product()
matrix.gene_Feyn()
matrix.show_feynman_figure()
matrix.collect_components()

