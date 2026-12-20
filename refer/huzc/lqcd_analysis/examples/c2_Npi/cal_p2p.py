import sys
lqcd_analysis = "../../"
sys.path.append(lqcd_analysis)
import include
from include.include_phys import gamma
import pickle
from time import time as timer
import numpy as np


from include.MPI.include_MPI_tool import  MPI_task_distribution,MPI_pass_numarr,MPI_print
from include import MPI_init,MPI_gather_np,MPI_scatter_np,MPI_scatter_np
import os


def branch2list(branch):
    squenlist = []
    for pair in branch:
        a,b = pair
        squenlist+= [a,b]
    return squenlist

def print_dict_structure_with_types(d, indent=0):
    for key, value in d.items():
        print("  " * indent + f"{key}: ", end="")
        if isinstance(value, dict):
            print("dict")
            print_dict_structure_with_types(value, indent + 1)
        elif isinstance(value, (list, tuple, set)):
            print(f"{type(value).__name__}[{len(value)}]")
            if value and isinstance(value[0], (dict, list, tuple, set)):  # If the element can still be recursed
                print_dict_structure_with_types({f"[{i}]": v for i, v in enumerate(value)}, indent + 1)
        else:
            print(type(value).__name__)

def main():

    t0 = timer()


    #! initail operator
    vdv_src  = np.random.random((50,50))
    vdv_snk  = np.random.random((50,50))
    vvv_src  = np.random.random((50,50,50))
    vvv_snk  = np.random.random((50,50,50))

    peram_u  =  np.random.random((4,4,50,50))
    peram_d  =  peram_u

    cal = include.Contract_BLD(Nex=50,tnotes=[0,1])

    cal.add_perambulator(peram=peram_u,flv='u',t=[0,1])
    cal.add_perambulator(peram=peram_u,flv='u',t=[0,0])
    cal.add_perambulator(peram=peram_u,flv='u',t=[1,1])
    cal.add_perambulator(peram=peram_d,flv='d',t=[0,1])
    cal.add_perambulator(peram=peram_d,flv='d',t=[0,0])
    cal.add_perambulator(peram=peram_d,flv='d',t=[1,1])
    cal.add_perambulator(peram=peram_d,flv='s',t=[0,0])
    print_dict_structure_with_types(cal.peram_lib)

    # cal.add_operator("N_snk",vvv_snk,[1,2,3]  ,['','',''], t=1)
    cal.add_operator( "N_snk",  vvv_snk, 'u1u2d3',     t=1)
    cal.add_dirac_contract([2,3],gamma(5))
    cal.add_operator( "Pi_snk", vdv_snk, 'Au4u5'  ,    t=1)
    cal.add_dirac_contract([4,5],gamma(15))
    cal.add_operator( "Pi_src", vdv_src, 'Au6u7',      t=0)
    cal.add_dirac_contract([6,7],gamma(15))
    cal.add_operator( "N_src",  vvv_src, 'Au8Ad9Au10', t=0)
    cal.add_dirac_contract([8,9],gamma(5))
    # cal.add_dirac_contract([1,10],gamma(0))
    # print(cal.quarks)
    # print(cal.dirac_contract)

    print_dict_structure_with_types(cal.operator)
    cal.check_operator()
    cal.list_operators()
    # cal.contract_by_indices([1,4,5,6,7,8,2,10,3,9])

    #! load connected braches of feynman figure
    p2p = pickle.load(open('proton_pi.pkl','rb'))
    p2p.show_feynman_figure()
    branches = p2p.get_branches()
    # print(branches)
    _re = {  }
    # print(_re)

    for branch in branches:
        # print(branch)
        sqlist = branch2list(branch)
        # print(sqlist)
        _re[branch] = cal.contract_by_indices(sqlist)
    pickle.dump(_re,open('contract_result.pkl','wb'))
    for key,value in _re.items():
        print(f"{key}:\n{value}\n")


    return 0

if __name__ == '__main__':
    import traceback
    try:main(  )
    except Exception as e:
        traceback.print_exc()




