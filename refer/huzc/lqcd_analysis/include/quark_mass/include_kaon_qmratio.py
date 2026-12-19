import numpy
import gvar
import sys
    
def ratio_ls2k( channel:        list,
                cfg_name_arr:   list,
                data_l_chifit:  list,
                data_s_chifit:  list,
                data_k_chifit:  list,
                outfile:        str,
                m_ka:           list,
                )-> int:
    "the function is used to calculate light plus strange quark mass from pion camparing with kaon"
    print(outfile)
    outfile1 = open(outfile,'wt')
    savedStdout = sys.stdout
    sys.stdout = outfile1
    print("(pion+eta_s)/kaon")
    print('{:20s}'.format("light&strange"),end='')
    for i in range(len(m_ka)):
        print('{:^15s}'.format(m_ka[i]),end='')
    print('\n',end='')
    ratio_ens_val = numpy.array([[gvar.gvar(0.0,0.0)]*9]*len(channel)) 
    nB = data_k_chifit[0][0].m_pi.shape[0]
    for ens in range(len(channel)):
        for j in range(3):
            for jj in range(3):
                lqm_sample = data_l_chifit[ens][j].m_quark
                sqm_sample = data_s_chifit[ens][jj].m_quark
                kqm_sample = data_k_chifit[ens][3*j+jj].m_quark
                ratio_lsk  = (lqm_sample+sqm_sample)/(kqm_sample*2)
                ratio_ens_val[ens,3*j+jj] = gvar.gvar(numpy.mean(ratio_lsk),(nB/(nB-1))**0.5*numpy.std(ratio_lsk))
        print('{:20s}'.format(cfg_name_arr[ens]),end=':')
        for oo in range(len(ratio_ens_val[ens,:])):
            print('{:^15s}'.format(ratio_ens_val[ens,oo]),end='')
        print("\n",end='')
    outfile1.close
    sys.stdout = savedStdout
    print(f"save light + strange quark mass ratio to \"{outfile}\" ")
    return 0
# ratio_ls2k()