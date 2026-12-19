import sympy
from sympy import symbols, Function, expand, Mul, Number, Symbol

import sys
lqcd_analysis = "../../"
sys.path.append(lqcd_analysis) 
import include

Ppi_plus   =   ( 
            symbols('u1u2d3',    commutative=False) 
            *  
            symbols('Ad4u5',    commutative=False)  
            *  
            symbols('Au6d7',    commutative=False) 
        )
Ppi0 =  ( 
        symbols('u1u2d3',    commutative=False) 
        * 
        ( (symbols('Au4u5',    commutative=False)- symbols('Ad4d5',    commutative=False))/2**0.5) 
        * 
        ( (symbols('Au6u7',    commutative=False)- symbols('Ad6d7',    commutative=False))/2**0.5)
        )
annilator  = (2/5**0.5 *Ppi_plus - 1/5**0.5*Ppi0)


Ppi_plus_dagger = - (  
            symbols('Ad13u14',    commutative=False) 
            * 
            symbols('Au11d12',    commutative=False) 
            * 
            symbols('Au8Ad9Au10',  commutative=False)
        )

Ppi0_dagger = -( 
            ( (symbols('Au13u14',    commutative=False)- symbols('Ad13d14',    commutative=False))/2**0.5) 
            * 
            ( (symbols('Au11u12',    commutative=False)- symbols('Ad11d12',    commutative=False))/2**0.5)
            *
            symbols('Au8Ad9Au10',  commutative=False)
        )
creater = (2/5**0.5 *Ppi_plus_dagger - 1/5**0.5*Ppi0_dagger)


# p_dagger   = -  symbols('Au11Ad12', commutative=False) * symbols('Ad13u14', commutative=False)

localization =  [ [1,2,3],[4,5],[6,7],[8,9,10],[11,12],[13,14]]
corre = annilator * creater
matrix = include.ME_QCD(corre,local_union=localization)
# matrix = include.ME_QCD(c2,local_union=localization)
matrix.expand_product()
matrix.gene_Feyn()
matrix.show_feynman_figure()
matrix.collect_components()

