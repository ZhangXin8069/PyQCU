import sympy
from sympy import symbols, Function, expand, Mul, Number, Symbol

def sy_pi0(lbes:list,dagger:bool,isosym=True):

    if dagger: c = -1
    else:      c = 1

    if isosym: 
        assert len(lbes) == 2
        l1,l2 = lbes
        return c * ( (symbols(f'Au{l1}u{l2}', commutative=False) - symbols(f'Ad{l1}d{l2}',    commutative=False))/2**0.5)
    else:      
        assert len(lbes) == 4
        l1,l2,l3,l4 = lbes
        return c* ( (symbols(f'Au{l1}u{l2}', commutative=False) - symbols(f'Ad{l3}d{l4}',    commutative=False))/2**0.5)

def sy_f1S(lbes:list,dagger:bool):
    assert len(lbes) == 2
    l1,l2 = lbes
    if dagger:  return  -symbols(f'As{l1}s{l2}',    commutative=False)   
    else:       return   symbols(f'As{l1}s{l2}',    commutative=False)


def sy_pi_plus(lbes:list,dagger:bool):
    assert len(lbes) == 2
    l1,l2 = lbes
    if dagger:  return  -symbols(f'Au{l1}d{l2}',    commutative=False)   
    else:       return   symbols(f'Ad{l1}u{l2}',    commutative=False)

def sy_proton(lbes:list, dagger:bool):
    assert len(lbes) == 3
    l1,l2,l3 = lbes
    if dagger:  return  -1*symbols(f'Au{l1}Ad{l2}Au{l3}',commutative=False)
    else:       return     symbols(f'u{l1}u{l2}d{l3}',   commutative=False) 

def sy_neutron(lbes:list, dagger:bool):
    l1,l2,l3 = lbes
    if dagger:  return   -1*symbols(f'Ad{l1}Au{l2}Ad{l3}',commutative=False)
    else:       return      symbols(f'd{l1}d{l2}u{l3}',   commutative=False) 

def sy_proton_pipi_Swave(lbes_proton:list,lbespi1:list,lbespi2:list,dagger:bool):
    l1,l2,l3     = lbes_proton
    l4,l5        = lbespi1
    l6,l7        = lbespi2
    if dagger:
        proton   =  sy_proton([l1,l2,l3],1)
        Ppi_plus =  sy_pi_plus([l4,l5],0) * sy_pi_plus([l6,l7],1) * proton 
        Ppi0     =  sy_pi0([l4,l5],0)   *    sy_pi0([l6,l7],0)  * proton
    else:
        proton   =  sy_proton([l1,l2,l3],0)
        Ppi_plus =  proton * sy_pi_plus([l4,l5],0) * sy_pi_plus([l6,l7],1) 
        Ppi0     =  proton *   sy_pi0([l4,l5],0)   *   sy_pi0([l6,l7],0)
    return (2/5**0.5 *Ppi_plus - 1/5**0.5*Ppi0)


def sy_proton_f1S(lbes_proton:list,lbespi1:list,lbespi2:list,dagger:bool):
    l1,l2,l3     = lbes_proton
    l4,l5        = lbespi1
    if dagger:
        proton   =  sy_proton([l1,l2,l3],1)
        f1S      =  sy_pi_plus([l4,l5],1) * proton 
    else:
        proton   =  sy_proton([l1,l2,l3],0)
        Ppi_plus =  proton * sy_pi_plus([l4,l5],0) * sy_pi_plus([l6,l7],1) 
        Ppi0     =  proton *   sy_pi0([l4,l5],0)   *   sy_pi0([l6,l7],0)
    return (2/5**0.5 *Ppi_plus - 1/5**0.5*Ppi0)






def sy_isovector_charge(lab_begin:int):

    def sy_isovector(lbes):
        assert len(lbes) == 2
        return (symbols(f'Au{l1}u{l2}', commutative=False) - symbols(f'Ad{l1}d{l2}',    commutative=False))

    
    loc_list = []
    nu = lab_begin
    for ga in range(8):
        l1 = nu
        l2 = nu + 1
        if ga == 0: sy  = sy_isovector([l1,l2])
        else:       sy += sy_isovector([l1,l2])
        nu += 2
        loc_list.append( [l1,l2] )
    return  sy,loc_list





