import sympy
from sympy import symbols, Function, expand, Mul, Number, Symbol

import sys
lqcd_analysis = "../../"
sys.path.append(lqcd_analysis) 
import include

p        =    symbols('u1u2d3',    commutative=False) 
p_dagger = -  symbols('Au4Ad5Au6', commutative=False) 
cur  =  (symbols('Au7u8', commutative=False) -  symbols('Ad7d8', commutative=False))

localization =  [ [1,2,3],[4,5,6],[7,8]  ]
corre = p * cur * p_dagger
matrix = include.ME_QCD(corre,local_union=localization)
matrix.expand_product()
matrix.gene_Feyn()
matrix.show_feynman_figure()
matrix.collect_components()

