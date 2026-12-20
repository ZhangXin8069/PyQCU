import sympy
from sympy import symbols, Function, expand, Mul, Number, Symbol

import sys
lqcd_analysis = "/home/wsl/application/lqcd_analysis/"
sys.path.append(lqcd_analysis) 
import include

p        =    symbols('u1u2d3',    commutative=False) 
p_dagger = -  symbols('Au4Ad5Au6', commutative=False) 

localization =  [ [1,2,3],[4,5,6]]
corre = p * p_dagger
matrix = include.ME_QCD(corre,local_union=localization)
# matrix = include.ME_QCD(c2,local_union=localization)
matrix.expand_product()
matrix.gene_Feyn()
matrix.show_feynman_figure()
matrix.collect_components()

