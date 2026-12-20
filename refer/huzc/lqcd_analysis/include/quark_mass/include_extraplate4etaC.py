import numpy
import gvar
import lsqfit
import sys
import pickle
import include.include_MPI_tool
import include.include_err4z
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import style
plt.switch_backend('Agg')

def get_length(ens):
    length_arr = numpy.array([24,24,32,32,48,48,32,48,32,48,48])
    return length_arr[ens]



def extraplate4etaC(
        MPI_comm,
        channel: list,
        cfg_name_arr: list,
        data_l_chifit:list , data_s_chifit:list,data_c_chifit:list,
        arr_lattice: list,
        za: any, zp:any,
        channal: list,
        sea_loc_l,sea_loc_s,
        output_path
    )->int:
    # print(cfg_name_arr)
    def func_extrap_etaC(inp, p):     ##fitting function to be fitted ----------------------------------------------------------------------------------
        # func = {'m_pi2':[],  'F_pi':[]}
        func = { }
        for i in range(len(channal)):
            yl = inp['m_ls'][i,:]
            ys = inp['m_ss'][i,:]
            yc = inp['m_cv'][i,:]
            a   = inp['a'][i,:]
            m_etaC = inp['m_etaC'][i,:]
            L   = inp['L'][i,:]


            key ='m_etaC^2 in '+inp['cfg_name'][i]
            func[key] = numpy.array([0.0]*3)
            # func[key] = numpy.array(( p['kc']*yc + p['ks']*ys + p['kl']*yl )\
            #                 *(1 + p['cm']*(a**2) + p['cl']*numpy.exp(-m_etaC*L/0.1973) ))
            func[key] = numpy.array(( p['kc']*yc + p['ks']*ys + p['kl']*yl )\
                            *(1 + p['cm']*(a**2) ))
                           # *(1 + p['cmk']*(a**2) +p['cml']*numpy.exp(-m_etaC*L/0.1973) ))
        return func
    #------------------------------------------------------------------------------------------------------------------------------------------------------
    def assemble_data(li,ave):                    #--------------------------------------------------------------------------------------------------------
        inp = {}
        oup = {}
        inp['cfg_name'] = cfg_name_arr
        if (ave):
            inp['m_etaC2']   = (gvar.gvar(ave_m_etaC,err_m_etaC))**2     #11x9
            # inp['m_etaC2']   = (gvar.gvar(ave_m_etaC,err_m_etaC))**2      #11x9
            inp['f_etaC']    = gvar.gvar(ave_f_etaC,err_f_etaC)           #11x9
            inp['m_etaC']  = ave_m_etaC
            inp['m_ls']    = ave_m_ls                               #11x9
            inp['m_ss']    = ave_m_ss
            inp['m_cv']    = ave_m_cv
            inp['a']       = ave_arr_a
            inp['L']       = ave_arr_L

            for i in range(len(channal)):
                # key ='f_ka in '+ inp['cfg_name'][i]
                key ='m_etaC^2 in '+ inp['cfg_name'][i]
                # oup[key]=numpy.array(inp['f_ka'][i])                   #np.array([a**2 for a in ])
                oup[key]=numpy.array(inp['m_etaC2'][i])                   #np.array([a**2 for a in ])
        else:
            # lat2Gev = 0.1973/ave_arr_a
            inp['m_etaC2']   = (gvar.gvar(m_etaC[:,:,li],err_m_etaC))**2     #11x9
            inp['f_etaC']    = gvar.gvar(f_etaC[:,:,li],err_f_etaC)             #11x9
            inp['m_etaC']    = m_etaC[:,:,li]
            # inp['m_etaC']    = ave_m_etaC
            inp['m_ls']    = m_ls[:,:,li]                                #11x9
            inp['m_ss']    = m_ss[:,:,li]
            inp['m_cv']    = m_cv[:,:,li]
            inp['a']       = arr_a[:,:,li]
            inp['L']       = arr_L[:,:,li]
            # inp['L']       = ave_arr_L


            for i in range(len(channal)):
                # key ='f_ka in '+ inp['cfg_name'][i]
                key ='m_etaC^2 in '+ inp['cfg_name'][i]
                # oup[key]=numpy.array(inp['f_ka'][i])                   #np.array([a**2 for a in ])
                oup[key]=numpy.array(inp['m_etaC2'][i])                   #np.array([a**2 for a in ])
        # inp,fit_data = assemble_chipt_data(,quark,sea_quark,aspace_arr,pi,f_pi,cfg_name)
        return inp,oup

    # def assemble_data(list,ave):                    #--------------------------------------------------------------------------------------------------------
    #     inp = {}
    #     oup = {}
    #     inp['cfg_name'] = cfg_name_arr
    #     if (ave):
    #         # lat2Gev = 0.1973/ave_arr_a
    #         inp['m_etaC2']   = (gvar.gvar(ave_m_etaC,err_m_etaC))**2      #11x9
    #         inp['m_ls']    = ave_m_ls                               #11x9
    #         inp['m_lv']    = ave_m_lv
    #         inp['m_ss']    = ave_m_ss
    #         inp['m_sv']    = ave_m_sv
    #         inp['a']       = ave_arr_a


    #         for i in range(len(channal)):
    #             key ='m_etaC^2 in '+ inp['cfg_name'][i]
    #             oup[key]=numpy.array(inp['m_etaC2'][i])                   #np.array([a**2 for a in ])
    #     else:
    #         # lat2Gev = 0.1973/ave_arr_a
    #         inp['m_etaC2']   = (gvar.gvar(m_etaC[:,:,list],err_m_etaC))**2      #11x9
    #         inp['m_ls']    = m_ls[:,:,list]                              #11x9
    #         inp['m_lv']    = m_lv[:,:,list]
    #         inp['m_ss']    = m_ss[:,:,list]
    #         inp['m_sv']    = m_sv[:,:,list]
    #         inp['a']       = arr_a[:,:,list]


    #         for i in range(len(channal)):
    #             key ='m_etaC^2 in '+ inp['cfg_name'][i]
    #             oup[key]=numpy.array(inp['m_etaC2'][i])                   #np.array([a**2 for a in ])
    #     # inp,fit_data = assemble_chipt_data(,quark,sea_quark,aspace_arr,pi,f_pi,cfg_name)
    #     return inp,oup
    #------------
    rank    = MPI_comm.Get_rank()
    mpisize = MPI_comm.Get_size()
    statistics = data_c_chifit[0][0].m_pi.shape[0]
    err_factor = (statistics/(statistics-1))**0.5



    m_etaC = numpy.array([[[0.0]*statistics]*3]*len(channal))         #11x9x4000
    err_m_etaC = numpy.array([[0.0]*3]*len(channal))                  #9x11
    ave_m_etaC = numpy.array([[0.0]*3]*len(channal))                  #9x11

    m_ls     = numpy.ones_like(m_etaC)
    ave_m_ls = numpy.ones_like(ave_m_etaC)
    m_ss     = numpy.ones_like(m_etaC)
    ave_m_ss = numpy.ones_like(ave_m_etaC)

    m_cv     = numpy.ones_like(m_etaC)
    ave_m_cv = numpy.ones_like(ave_m_etaC)

    arr_a    = numpy.ones_like(m_etaC)
    arr_L    = numpy.ones_like(m_etaC)
    ave_arr_a= numpy.ones_like(ave_m_etaC)
    ave_arr_L= numpy.ones_like(ave_m_etaC)
    arr_zm   = numpy.ones_like(m_etaC)
    arr_za   = numpy.ones_like(m_etaC)

    ave_arr_z= numpy.ones_like(ave_m_etaC)
    f_etaC = numpy.array([[[0.0]*statistics]*3]*len(channal))         #11x9x4000
    err_f_etaC = numpy.array([[0.0]*3]*len(channal))                  #9x11
    ave_f_etaC = numpy.array([[0.0]*3]*len(channal))                  #9x11

    for ii in range(len(channal)):
        for i in range(3):                  #c quark circle
            arr_a[ii,i,:]  = arr_lattice[ii,:]
            arr_zm[ii,i,:] = za[ii,:]/zp[ii,:]
            arr_za[ii,i,:] = za[ii,:]
            arr_L[ii,i,:]  = arr_lattice[ii,:]*get_length(channal[ii])

            ave_arr_a[ii,i]= numpy.mean(arr_lattice[ii,:])
            ave_arr_L[ii,i]= numpy.mean(arr_L[ii,i,:])

            f_etaC[ii,i,:]   = data_c_chifit[ii][i].f_pi[:]*(0.1973/arr_a[ii,i,:])*arr_za[ii,i,:]

            m_etaC[ii,i,:] = data_c_chifit[ii][i].m_pi[:]*(0.1973/arr_a[ii,i,:])

            m_ls[ii,i,:]   = data_l_chifit[ii][sea_loc_l[ii]].m_quark[:]*(0.1973/arr_a[ii,i,:])*arr_zm[ii,i,:]

            m_ss[ii,i,:]   = data_s_chifit[ii][sea_loc_s[ii]].m_quark[:]*(0.1973/arr_a[ii,i,:])*arr_zm[ii,i,:]

            m_cv[ii,i,:]   = data_c_chifit[ii][i].m_quark[:]*(0.1973/arr_a[ii,i,:])*arr_zm[ii,i,:]

            err_f_etaC[ii,i] = err_factor*numpy.std(f_etaC[ii,i,:])
            ave_f_etaC[ii,i] = numpy.mean(f_etaC[ii,i,:])


            ave_m_ls[ii,i] = numpy.mean(m_ls[ii,i,:])
            ave_m_ss[ii,i] = numpy.mean(m_ss[ii,i,:])
            ave_m_cv[ii,i] = numpy.mean(m_cv[ii,i,:])

            err_m_etaC[ii,i] = err_factor*numpy.std(m_etaC[ii,i,:])
            ave_m_etaC[ii,i] = numpy.mean(m_etaC[ii,i,:])












    #--------------------------------------

    # m_etaC = numpy.array([[[0.0]*statistics]*9]*len(channal))         #11x9x4000
    # err_m_etaC = numpy.array([[0.0]*9]*len(channal))                  #9x11
    # ave_m_etaC = numpy.array([[0.0]*9]*len(channal))                  #9x11
    # m_ls     = numpy.ones_like(m_etaC)
    # ave_m_ls = numpy.ones_like(ave_m_etaC)
    # m_lv     = numpy.ones_like(m_etaC)
    # ave_m_lv = numpy.ones_like(ave_m_etaC)
    # m_ss     = numpy.ones_like(m_etaC)
    # ave_m_ss = numpy.ones_like(ave_m_etaC)
    # m_sv     = numpy.ones_like(m_etaC)
    # ave_m_sv = numpy.ones_like(ave_m_etaC)
    # arr_a    = numpy.ones_like(m_etaC)
    # ave_arr_a= numpy.ones_like(ave_m_etaC)
    # arr_z    = numpy.ones_like(m_etaC)
    # ave_arr_z= numpy.ones_like(ave_m_etaC)

    # for ens in range(len(channal)):
    #     for i in range(3):                  #l quark circle
    #         for j in range(3):              #s quark circleFF
    #             arr_a[ens,3*i+j,:] = arr_lattice[ens,:]
    #             arr_z[ens,3*i+j,:] = za[ens,:]/zp[ens,:]

    #             ave_arr_a[ens,3*i+j] = numpy.mean(arr_lattice[ens,:])
    #             ave_arr_z[ens,3*i+j] = numpy.mean(arr_z[ens,:])

    #             m_etaC[ens,3*i+j,:] = data_c_chifit[ens][3*i+j].m_pi[:]*(0.1973/arr_a[ens,3*i+j,:])

    #             m_ls[ens,3*i+j,:] = data_l_chifit[ens][sea_loc_l[ens]].m_quark[:]*(0.1973/arr_a[ens,3*i+j,:])*arr_z[ens,3*i+j,:]
    #             m_lv[ens,3*i+j,:] = data_l_chifit[ens][i].m_quark[:]*(0.1973/arr_a[ens,3*i+j,:])*arr_z[ens,3*i+j,:]

    #             m_ss[ens,3*i+j,:] = data_s_chifit[ens][sea_loc_s[ens]].m_quark[:]*(0.1973/arr_a[ens,3*i+j,:])*arr_z[ens,3*i+j,:]
    #             m_sv[ens,3*i+j,:] = data_s_chifit[ens][j].m_quark[:]*(0.1973/arr_a[ens,3*i+j,:])*arr_z[ens,3*i+j,:]

    #             err_m_etaC[ens,3*i+j] = err_factor*numpy.std(m_etaC[ens,3*i+j,:])
    #             ave_m_etaC[ens,3*i+j] = numpy.mean(m_etaC[ens,3*i+j,:])
    #             ave_m_ls[ens,3*i+j] = numpy.mean(m_ls[ens,3*i+j,:])
    #             ave_m_lv[ens,3*i+j] = numpy.mean(m_lv[ens,3*i+j,:])
    #             ave_m_ss[ens,3*i+j] = numpy.mean(m_ss[ens,3*i+j,:])
    #             ave_m_sv[ens,3*i+j] = numpy.mean(m_sv[ens,3*i+j,:])

    ini_val_v = {
            'kc':1,'ks':1,
                 'kl':1,
                 'cm':1,
    }
    inp,fit_data = assemble_data(li=0,ave=1)     #0: the serial number #1: wherther use the average to calcalate.
    print(inp,fit_data)
    if rank==0:
        fit_ave_v = lsqfit.nonlinear_fit(
                    data  = (inp,fit_data),                         #data to be fitted
                    fcn   = func_extrap_etaC,                       #funcion to be fitted
                    # prior = ini_val1,
                    p0    = ini_val_v,                                #initial value without error
                    debug = True,
                    svdcut=1e-8
        )
        print(fit_ave_v.format(True))
    dir_res_para = []
    local_task = include.include_MPI_tool.MPI_task_distribution(statistics,mpisize)
    def fit_MPI():
        for i in local_task[rank]:
            inp,fit_data = assemble_data(li=i,ave=0)     #0: the serial number #1: wherther use the average to calcalate.
            fit_sample = lsqfit.nonlinear_fit(
                        data  = (inp,fit_data),                         #data to be fitted
                        fcn   = func_extrap_etaC,                       #funcion to be fitted
                        # prior = ini_val1,
                        p0    = ini_val_v,                                #initial value without error
                        debug = True,
                        svdcut=1e-8
            )
            dir_res_para.append(fit_sample.p)
        if rank ==0:
            for process in range(1,mpisize):
                rev_dir = MPI_comm.recv(source=process, tag=823225)
                print(f"reseive data from rank:{process}")
                # for k in keys:
                dir_res_para.extend(rev_dir)
        else:
            MPI_comm.send(dir_res_para,dest=0,tag=823225)
        return 0
    fit_MPI()
    # exit()    if rank==0:
    if rank==0:
        pickle.dump(dir_res_para,open(f"./{output_path}/func_paras_metaC.pickle","wb"))
        print(f"save function pameters to \"./{output_path}/func_paras_metaC.pickle\"")
        para_keys = ini_val_v.keys()
        result_para = {}
        print("\n")
        for k in para_keys:
            result_para[k] = numpy.array( [a[k].mean for a in dir_res_para] )

            print(k,":",
                "{:^15}".format( gvar.gvar( numpy.mean(result_para[k]),err_factor*numpy.std(result_para[k]) ) ),
                end=""
            )
        print("\n")


    return 0



#----------------------------------------------------------------------------------------------------------------------------
def func_etaC_vs_qm(
        MPI_comm,
        channel: list,
        cfg_name_arr: list,
        data_l_chifit:list , data_s_chifit:list,data_c_chifit:list,
        arr_lattice: list,
        za: any, zp:any,
        channal: list,
        sea_loc_l,sea_loc_s,
        output_path):
    from scipy.optimize import fsolve

    def solve_c_qm(m):
        c = m[0]
        return [
            m_ETA**2 - (p['kc']*c + p['ks']*s + p['kl']*l ),
        ]
    ##--------------------
    def plot_xy_cqm2metaC(p_dir_Boost,mc,ml_Boots, ms_Boots, alattice_Boots):
        statis = len(p_dir_Boost)
        metaC_boots = numpy.array([100000000.0 for j in range(statis)])
        keys = list(dir_paras[0].keys())

        for i in range(statis):
            metaC_boots[i] = func_cqm2meta2_tot(
                p_single=p_dir_Boost[i],
                mcv_single=mc,
                mss_single=ms_Boots[i],
                mls_single=ml_Boots[i],
                alattice_single=alattice_Boots[i]
            )
            metaC_boots[i]= metaC_boots[i]**0.5
        return gvar.gvar(numpy.mean(metaC_boots),numpy.std(metaC_boots))
    ##---------------------------------------------------------------------------------------------------------
    def func_cqm2meta2_tot(
            p_single,
            mcv_single,
            mss_single,
            mls_single,
            alattice_single
        ):
        # print(p_single['blv'].mean)
        meta2 = (
            ( p_single['kl'].mean*mls_single + p_single['ks'].mean*mss_single + p_single['kc'].mean*mcv_single )\
            *(1 + p_single['cm'].mean*(alattice_single**2))
        )
        return meta2
    ##--------------------
    def func_corr_etaC_data(
            metaC_single,
            p_single,
            mcv_single,
            mss_single,      #strange valance; strange sea
            mls_single,
            ms_phys_single,
            ml_phys_single,
            alattice_single):
        metaC2_cor = +func_cqm2meta2_tot(p_single,mcv_single,ms_phys_single,ml_phys_single,alattice_single)\
                     -func_cqm2meta2_tot(p_single,mcv_single,mss_single,    mls_single,    alattice_single)
        return (metaC_single**2 + metaC2_cor)
    ##--------------------
    def corr_metaC_data_boost(
            metaC_1D,
            p_1D,
            mcv_1D,
            mss_1D,
            mls_1D,
            ms_phys_1D,
            ml_phys_1D,
            alattice_1D):
        stats = metaC_1D.shape[0]
        metaC2_boots = numpy.array([0.0 for i in range(stats)])
        metaC2_boots = numpy.array([
            func_corr_etaC_data(metaC_1D[i],p_1D[i],mcv_1D[i],mss_1D[i],mls_1D[i],ms_phys_1D[i],ml_phys_1D[i],alattice_1D[i]) for i in range(stats)
        ])

        return statistics_data(metaC2_boots)**(0.5)



    ##---------------------------------------------------------------------------------------------------------

    ##---------------------------------------------------------------------------------------------------------
    rank    = MPI_comm.Get_rank()
    mpisize = MPI_comm.Get_size()

   ###---------------------------------------------------------------------------------------
    statistics = data_c_chifit[0][0].m_pi.shape[0]
    err_factor = (statistics/(statistics-1))**0.5
    m_etaC = numpy.array([[[0.0]*statistics]*3]*len(channal))         #11x9x4000
    err_m_etaC = numpy.array([[0.0]*3]*len(channal))                  #9x11
    ave_m_etaC = numpy.array([[0.0]*3]*len(channal))                  #9x11

    m_ls     = numpy.ones_like(m_etaC)
    ave_m_ls = numpy.ones_like(ave_m_etaC)
    m_ss     = numpy.ones_like(m_etaC)
    ave_m_ss = numpy.ones_like(ave_m_etaC)

    m_cv     = numpy.ones_like(m_etaC)
    ave_m_cv = numpy.ones_like(ave_m_etaC)

    arr_a    = numpy.ones_like(m_etaC)
    arr_L    = numpy.ones_like(m_etaC)
    ave_arr_a= numpy.ones_like(ave_m_etaC)
    ave_arr_L= numpy.ones_like(ave_m_etaC)
    arr_zm   = numpy.ones_like(m_etaC)
    arr_za   = numpy.ones_like(m_etaC)

    ave_arr_z= numpy.ones_like(ave_m_etaC)
    f_etaC = numpy.array([[[0.0]*statistics]*3]*len(channal))         #11x9x4000
    err_f_etaC = numpy.array([[0.0]*3]*len(channal))                  #9x11
    ave_f_etaC = numpy.array([[0.0]*3]*len(channal))                  #9x11

    for ii in range(len(channal)):
        for i in range(3):                  #c quark circle
            arr_a[ii,i,:]  = arr_lattice[ii,:]
            arr_zm[ii,i,:] = za[ii,:]/zp[ii,:]
            arr_za[ii,i,:] = za[ii,:]
            arr_L[ii,i,:]  = arr_lattice[ii,:]*get_length(channal[ii])

            ave_arr_a[ii,i]= numpy.mean(arr_lattice[ii,:])
            ave_arr_L[ii,i]= numpy.mean(arr_L[ii,i,:])

            f_etaC[ii,i,:]   = data_c_chifit[ii][i].f_pi[:]*(0.1973/arr_a[ii,i,:])*arr_za[ii,i,:]

            m_etaC[ii,i,:] = data_c_chifit[ii][i].m_pi[:]*(0.1973/arr_a[ii,i,:])

            m_ls[ii,i,:]   = data_l_chifit[ii][sea_loc_l[ii]].m_quark[:]*(0.1973/arr_a[ii,i,:])*arr_zm[ii,i,:]

            m_ss[ii,i,:]   = data_s_chifit[ii][sea_loc_s[ii]].m_quark[:]*(0.1973/arr_a[ii,i,:])*arr_zm[ii,i,:]

            m_cv[ii,i,:]   = data_c_chifit[ii][i].m_quark[:]*(0.1973/arr_a[ii,i,:])*arr_zm[ii,i,:]

            err_f_etaC[ii,i] = err_factor*numpy.std(f_etaC[ii,i,:])
            ave_f_etaC[ii,i] = numpy.mean(f_etaC[ii,i,:])


            ave_m_ls[ii,i] = numpy.mean(m_ls[ii,i,:])
            ave_m_ss[ii,i] = numpy.mean(m_ss[ii,i,:])
            ave_m_cv[ii,i] = numpy.mean(m_cv[ii,i,:])

            err_m_etaC[ii,i] = err_factor*numpy.std(m_etaC[ii,i,:])
            ave_m_etaC[ii,i] = numpy.mean(m_etaC[ii,i,:])

    dir_paras = pickle.load(open(f"./{output_path}/func_paras_metaC.pickle","rb"))
    for k in list(dir_paras[0].keys()):
        print("{:^15}".format(k),end="")
    print("")
    for k in list(dir_paras[0].keys()):
        print("{:^15}".format(statistics_data(numpy.array([dir_paras[i][k].mean for i in range(len(dir_paras))] ) )),end="")
    print("")

    statistic = len(dir_paras)
    # print("<blv+bls>=",statistics_data(numpy.array([dir_paras[i]['bls'].mean + dir_paras[i]['blv'].mean for i in range(statistic) ])))
    # print("<bsv+bss>=",statistics_data(numpy.array([dir_paras[i]['bss'].mean + dir_paras[i]['bsv'].mean for i in range(statistic) ])))
    m_etaC_phy = gvar.gvar("2.9899(4)")
    # m_Kp_phy = gvar.gvar("0.49161(15)")   #old version
    # m_Kp_phy = gvar.gvar("0.49144(15)")
    # m_l_phy  = gvar.gvar("0.00345(11)")
    # m_l_phy  = gvar.gvar("0.003457(49)")

    arr_m_etaC_phy = numpy.random.normal(
        loc = m_etaC_phy.mean , scale= m_etaC_phy.sdev, size = statistic
    )
    m_udsl_boots = pickle.load(open(f"./{output_path}/m_udsl_boots.pickle","rb"))
    arr_m_l_phy = m_udsl_boots['l']
    arr_m_s_phy = m_udsl_boots['s']
    err_fac = (statistic/(statistic-1))**(0.5)
    print(statistic)
    c = numpy.ones((statistic))
    para_keys = list( dir_paras[0].keys())
    print(para_keys)
    p={}
    for i in range(statistic):
        m_ETA = arr_m_etaC_phy[i]
        l    = arr_m_l_phy[i]
        s    = arr_m_s_phy[i]

        for k in para_keys:
            p[k] = dir_paras[i][k].mean
        # print(p)
        sol = fsolve(solve_c_qm,[1.0])
        c[i] = sol[0]
    # print(f"save u,d,s,c mass to ./{output_path}/m_udsl_boots.pickle")
    print("c:",gvar.gvar(numpy.mean(c),err_fac*numpy.std(c)))
    # print("u:",gvar.gvar(numpy.mean(u),err_fac*numpy.std(u)))
    # print("d:",gvar.gvar(numpy.mean(d),err_fac*numpy.std(d)))
    # print("l:",gvar.gvar(numpy.mean(arr_m_l_phy),err_fac*numpy.std(arr_m_l_phy)))
    # print("s:",gvar.gvar(numpy.mean(s),err_fac*numpy.std(s)))
    # print("u/d:",gvar.gvar(numpy.mean(u/d),err_fac*numpy.std(u/d)))
    print( "c/s:", gvar.gvar(numpy.mean(c/arr_m_s_phy),err_fac*numpy.std(c/arr_m_s_phy)) )
    ##plot sqm vs kaon ------------------------------------------------------------------------------------
    metaC_y_plot_list = []
    c_x_plot_arr   = numpy.linspace(start=1.1,stop=1.3,num=200)
    #continuun case
    metaC_y_plot_arr = numpy.array([
        plot_xy_cqm2metaC(
            p_dir_Boost=dir_paras,
            mc=c_x_plot_arr[i],
            ml_Boots=arr_m_l_phy,
            ms_Boots=arr_m_s_phy,
            alattice_Boots=numpy.zeros(arr_m_l_phy.shape[0]))
        for i in range(c_x_plot_arr.shape[0])
    ])
    metaC_y_plot_list.append(metaC_y_plot_arr)


    a_boots_ens11 = include.include_err4z.lattice_bootstrp(nB=4000,read=1,write=0)
    for a_order in [0,6,10]:
        metaC_y_plot_arr = numpy.array([
            plot_xy_cqm2metaC(
                p_dir_Boost=dir_paras,
                mc=c_x_plot_arr[i],
                ms_Boots=arr_m_s_phy,
                ml_Boots=arr_m_l_phy,
                alattice_Boots=a_boots_ens11[a_order,:]) for i in range(c_x_plot_arr.shape[0])
            ])
       # mk2_y_plot_arr = numpy.array([
       #      plot_xy_sqm2mk(
       #          p_dir_Boost=dir_paras,ml_Boots=arr_m_l_phy,ms=s_x_plot_arr[i],alattice_Boots=a_boots_ens11[a_order,:]) for i in range(s_x_plot_arr.shape[0])
       #  ])
        metaC_y_plot_list.append(metaC_y_plot_arr)

    ##-------------------------------------------------------------------------------------------------------
    corr_metaC = numpy.array([[gvar.gvar(0.0,0.0)]*3]*len(channal))
    for ens in range(len(channal)):
        for i in range(3):                  #c quark circle
                corr_metaC[ens,i] = corr_metaC_data_boost(
                                        metaC_1D=m_etaC[ens,i,:],
                                        p_1D=dir_paras,
                                        mcv_1D=m_cv[ens,i,:],
                                        mss_1D=m_ss[ens,i,:],
                                        mls_1D=m_ls[ens,i,:],
                                        ms_phys_1D=arr_m_s_phy,
                                        ml_phys_1D=arr_m_l_phy,
                                        alattice_1D=arr_a[ens,i,:]
                                    )
    # print(corr_mk)




    ##-------------------------------------------------------------------------------------------------------
    plot_mk2_vs_lattice(
        channal,
        x_band1=c_x_plot_arr,y_band1_list = metaC_y_plot_list,
        data_ori_s=numpy.array([[statistics_data(m_cv[ens,i,:])  for i in range(3)] for ens in range(len(channal))]),  data_ori_k = corr_metaC,
        output_path=output_path
    )
    return 0



def plot_mk2_vs_lattice(
        channal,
        x_band1,y_band1_list,
        data_ori_s,data_ori_k,
        output_path
):
    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    size = [0.13,0.15,0.82,0.8]       ##left,buttom, wide ,high
    ax = plt.axes(size)
    colors = ["black","red","blue","green"]
    labels = ["Continuum","a=0.105fm","a=0.0775fm","a=0.0519fm"]
    alphas = [0.1,0.05,0.05,0.1]
    # print(y_band1_list)
    for i in range(4):
        ax.fill_between(
            x_band1,
            [(a.mean-a.sdev) for a in y_band1_list[i]],
            [(a.mean+a.sdev) for a in y_band1_list[i]],
            alpha=alphas[i],
            color=colors[i],
            label=labels[i]
        )
        ax.plot(
            x_band1,
            [a.mean for a in y_band1_list[i]],
            color=colors[i],
            linewidth=3,linestyle="-",
        )
    print(data_ori_s.shape)
    print(data_ori_k.shape)
    fillstyle="none"
    # for ens in (11):
    ii=-1
    for ens in channal[:]:
        ii=ii+1
        if ens==0:
            color = "red"
            lab=0
        elif ens==6:
            color = "blue"
            lab=1
        elif ens==10:
            color ="green"
            fillstyle="full"
        j=0
        for i in range(3):                  #c quark circle
                # ax.errorbar(data_ori_s[ii,3*i+j].mean ,data_ori_k[ii,3*i+j].mean,
                #     yerr=data_ori_k[ii,3*i+j].sdev,
                #     ecolor=color,
                #     linewidth=0 ,elinewidth=3,
                #     marker='o', markersize=8,color=color,
                #     # label = f"corrected",
                #     capthick=5,                                                             # Error cap width
                #     capsize=5,                                                              # Error cap size
                #     mew=1,
                #     linestyle="none",
                #     fillstyle=fillstyle
                # )

                if(ens==0 and i==0 and j==0):
                    ax.errorbar(
                        data_ori_s[ii,i].mean ,data_ori_k[ii,i].mean,
                        yerr=data_ori_k[ii,i].sdev,
                        ecolor=color,
                        linewidth=0 ,elinewidth=3,
                        marker='o', markersize=10,color=color,
                        label = f"a=0.1053fm",
                        capthick=5,                                                             # Error cap width
                        capsize=5,                                                              # Error cap size
                        mew=1,
                        linestyle="none",
                        fillstyle=fillstyle
                    )
                elif(ens==6 and i==0 and j==0):
                    ax.errorbar(
                        data_ori_s[ii,i].mean ,data_ori_k[ii,i].mean,
                        yerr=data_ori_k[ii,i].sdev,
                        ecolor=color,
                        linewidth=0 ,elinewidth=3,
                        marker='o', markersize=10,color=color,
                        label = f"a=0.0775fm",
                        capthick=5,                                                             # Error cap width
                        capsize=5,                                                              # Error cap size
                        mew=1,
                        linestyle="none",
                        fillstyle=fillstyle
                    )
                elif(ens==10 and i==0 and j==0):
                    ax.errorbar(
                        data_ori_s[ii,i].mean ,data_ori_k[ii,i].mean,
                        yerr=data_ori_k[ii,i].sdev,
                        ecolor=color,
                        linewidth=0 ,elinewidth=3,
                        marker='o', markersize=10,color=color,
                        label = f"a=0.0519fm",
                        capthick=5,                                                             # Error cap width
                        capsize=5,                                                              # Error cap size
                        mew=1,
                        linestyle="none",
                        fillstyle=fillstyle
                    )
                else:
                    ax.errorbar(
                        data_ori_s[ii,i].mean ,data_ori_k[ii,i].mean,
                        yerr=data_ori_k[ii,i].sdev,
                        ecolor=color,
                        linewidth=0 ,elinewidth=3,
                        marker='o', markersize=10,color=color,
                        # label = f"a=0.0519fm",
                        capthick=5,                                                             # Error cap width
                        capsize=5,                                                              # Error cap size
                        mew=1,
                        linestyle="none",
                        fillstyle=fillstyle
                    )



    #----------------------------------------------------------------
    plt.gca().set( xlim=(1.2, 1.3))
    plt.gca().set( ylim=(2.95,3.25))
    leg = ax.legend(loc='upper left',
                    frameon=False,
                    fontsize=25,ncol=2)

    plt.grid(False)
    plt.xlabel(r'$m_{c}(GeV)$',fontsize=35,labelpad = 3)	# x-axis title
    plt.ylabel(r'$m_{\eta_c}$(GeV)',fontsize=35,labelpad = 3)	# x-axis title

    ax.tick_params(axis='both',colors='black'), ## Set axis colors
    ax.tick_params( which='major',
        direction='in',
        width=5,length=12) ## Set major ticks
    ax.minorticks_on()    ## Enable minor ticks
    ax.tick_params(axis="both",
        which="minor",
        direction="in",
        width=3, length=8)## Set minor ticks
    plt.xticks(fontsize=30)
    plt.yticks(fontsize=30)
    # plt.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.gca().set( xlim=(0, 25))
    # plt.gca().set( ylim=(0, 0.13))

    ax.spines['top'].set_color('black')  # Set the 'spine' to black
    ax.spines['bottom'].set_color('black')  # Set the 'spine' to black
    ax.spines['right'].set_color('black')  # Set the 'spine' to black
    ax.spines['left'].set_color('black')  # Set the 'spine' to black

    bwith = 4 # Border width set to 2; setting the width of box as 2
    ax.spines['bottom'].set_linewidth(bwith)
    ax.spines['left'].set_linewidth(bwith)
    ax.spines['top'].set_linewidth(bwith)
    ax.spines['right'].set_linewidth(bwith)
    plt.savefig(f"./{output_path}/figure/etaC_vs_lattice.png")
    plt.savefig(f"./{output_path}/figure/etaC_vs_lattice.pdf")
    print(f"./{output_path}/figure/etaC_vs_lattice.png")

    return 0

def statistics_data(arr_1D):
    return gvar.gvar(numpy.mean(arr_1D),numpy.std(arr_1D))




##f_kaon---------------------------------------------------------------------------
def extraplate4f_ka(
        MPI_comm,
        channel: list,
        cfg_name_arr: list,
        data_l_chifit:list , data_s_chifit:list,data_c_chifit:list,
        arr_lattice: list,
        za: any, zp:any,
        channal: list,
        sea_loc_l,sea_loc_s,
        output_path
    )->int:
    # print(cfg_name_arr)
    def func_extrap_f_ka(inp, p):     ##fitting function to be fitted ----------------------------------------------------------------------------------
        # func = {'m_pi2':[],  'F_pi':[]}
        func = { }
        for i in range(len(channal)):
            ylv = inp['m_lv'][i,:]                  #9
            yls = inp['m_ls'][i,:]
            ysv = inp['m_sv'][i,:]
            yss = inp['m_ss'][i,:]
            a   = inp['a'][i,:]
            m_etaC = inp['m_etaC'][i,:]
            L   = inp['L'][i,:]

            m_s_phys=0.0976
            key ='f_ka in '+inp['cfg_name'][i]
            func[key] = numpy.array([0.0]*9)
            func[key] = numpy.array(
                ( p['df']+p['dlv']*ylv+p['dls']*yls +p['dsv']*ysv +p['dss']*yss )\
                *( 1 + p['cfk']*a**2  + p['cfl']*numpy.exp(-m_etaC*L/0.1973) )
               # *( 1 + p['cfk']*a**2 )
            )

               # *( 1 + p['cfk']*a**2 + p['cfk0']*a**4 ))
            # func[key] = numpy.array(
            #         p['c0']*( 1 + p['ca']*a**2) + p['clv']*ylv +p['cls']*yls + p['csv']*(ysv-m_s_phys)+p['css']*(yss-m_s_phys)
            #     )
        return func

    def assemble_data(li,ave):                    #--------------------------------------------------------------------------------------------------------
        inp = {}
        oup = {}
        inp['cfg_name'] = cfg_name_arr
        if (ave):
            inp['f_ka']    = gvar.gvar(ave_f_ka,err_f_ka)           #11x9
            inp['m_etaC']    = ave_m_etaC
            inp['m_ls']    = ave_m_ls                               #11x9
            inp['m_lv']    = ave_m_lv
            inp['m_ss']    = ave_m_ss
            inp['m_sv']    = ave_m_sv
            inp['a']       = ave_arr_a
            inp['L']       = ave_arr_L

            for i in range(len(channal)):
                key ='f_ka in '+ inp['cfg_name'][i]
                oup[key]=numpy.array(inp['f_ka'][i])                   #np.array([a**2 for a in ])
        else:
            # lat2Gev = 0.1973/ave_arr_a
            # inp['m_etaC2']   = (gvar.gvar(m_etaC[:,:,list],err_m_etaC))**2     #11x9
            inp['f_ka']    = gvar.gvar(f_ka[:,:,li],err_f_ka)             #11x9
            inp['m_etaC']    = m_etaC[:,:,li]
            # inp['m_etaC']    = ave_m_etaC
            inp['m_ls']    = m_ls[:,:,li]                                #11x9
            inp['m_lv']    = m_lv[:,:,li]
            inp['m_ss']    = m_ss[:,:,li]
            inp['m_sv']    = m_sv[:,:,li]
            inp['a']       = arr_a[:,:,li]
            inp['L']       = arr_L[:,:,li]
            # inp['L']       = ave_arr_L


            for i in range(len(channal)):
                key ='f_ka in '+ inp['cfg_name'][i]
                oup[key]=numpy.array(inp['f_ka'][i])                   #np.array([a**2 for a in ])
        # inp,fit_data = assemble_chipt_data(,quark,sea_quark,aspace_arr,pi,f_pi,cfg_name)
        return inp,oup
    #-----------------------------------------------------------------------------------------------------

    rank    = MPI_comm.Get_rank()
    mpisize = MPI_comm.Get_size()


    statistics = data_c_chifit[0][0].m_pi.shape[0]
    err_factor = (statistics/(statistics-1))**0.5


    m_etaC = numpy.array([[[0.0]*statistics]*9]*len(channal))         #11x9x4000
    err_m_etaC = numpy.array([[0.0]*9]*len(channal))                  #9x11
    ave_m_etaC = numpy.array([[0.0]*9]*len(channal))                  #9x11
    m_ls     = numpy.ones_like(m_etaC)
    ave_m_ls = numpy.ones_like(ave_m_etaC)
    m_lv     = numpy.ones_like(m_etaC)
    ave_m_lv = numpy.ones_like(ave_m_etaC)
    m_ss     = numpy.ones_like(m_etaC)
    ave_m_ss = numpy.ones_like(ave_m_etaC)
    m_sv     = numpy.ones_like(m_etaC)
    ave_m_sv = numpy.ones_like(ave_m_etaC)
    arr_a    = numpy.ones_like(m_etaC)
    arr_L    = numpy.ones_like(m_etaC)
    ave_arr_a= numpy.ones_like(ave_m_etaC)
    ave_arr_L= numpy.ones_like(ave_m_etaC)
    arr_zm   = numpy.ones_like(m_etaC)
    arr_za   = numpy.ones_like(m_etaC)
    ave_arr_z= numpy.ones_like(ave_m_etaC)
    f_ka = numpy.array([[[0.0]*statistics]*9]*len(channal))         #11x9x4000
    err_f_ka = numpy.array([[0.0]*9]*len(channal))                  #9x11
    ave_f_ka = numpy.array([[0.0]*9]*len(channal))                  #9x11

    for ii in range(len(channal)):
        for i in range(3):                  #l quark circle
            for j in range(3):              #s quark circleFF
                arr_a[ii,3*i+j,:]  = arr_lattice[ii,:]
                arr_zm[ii,3*i+j,:] = za[ii,:]/zp[ii,:]
                arr_za[ii,3*i+j,:] = za[ii,:]
                arr_L[ii,3*i+j,:]  = arr_lattice[ii,:]*get_length(channal[ii])

                ave_arr_a[ii,3*i+j]= numpy.mean(arr_lattice[ii,:])
                ave_arr_L[ii,3*i+j]= numpy.mean(arr_L[ii,3*i+j,:])

                f_ka[ii,3*i+j,:]   = data_c_chifit[ii][3*i+j].f_pi[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_za[ii,3*i+j,:]

                m_etaC[ii,3*i+j,:] = data_c_chifit[ii][3*i+j].m_pi[:]*(0.1973/arr_a[ii,3*i+j,:])

                m_ls[ii,3*i+j,:]   = data_l_chifit[ii][sea_loc_l[ii]].m_quark[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_zm[ii,3*i+j,:]
                m_lv[ii,3*i+j,:]   = data_l_chifit[ii][i].m_quark[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_zm[ii,3*i+j,:]

                m_ss[ii,3*i+j,:]   = data_s_chifit[ii][sea_loc_s[ii]].m_quark[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_zm[ii,3*i+j,:]
                m_sv[ii,3*i+j,:]   = data_s_chifit[ii][j].m_quark[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_zm[ii,3*i+j,:]

                err_f_ka[ii,3*i+j] = err_factor*numpy.std(f_ka[ii,3*i+j,:])
                ave_f_ka[ii,3*i+j] = numpy.mean(f_ka[ii,3*i+j,:])

                ave_m_etaC[ii,3*i+j] = numpy.mean(m_etaC[ii,3*i+j,:])

                ave_m_ls[ii,3*i+j] = numpy.mean(m_ls[ii,3*i+j,:])
                ave_m_lv[ii,3*i+j] = numpy.mean(m_lv[ii,3*i+j,:])
                ave_m_ss[ii,3*i+j] = numpy.mean(m_ss[ii,3*i+j,:])
                ave_m_sv[ii,3*i+j] = numpy.mean(m_sv[ii,3*i+j,:])
    if rank==0:
        print("ave_arr_L:\n",ave_arr_L)
        print("ave_m_etaC\n",ave_m_etaC)
        print(ave_arr_L*ave_m_etaC/0.1973)
    # exit()
    ini_val_v = {
        'df':0.130,
        'dlv':0.2,'dls':0.1,
        'dsv':0.2,'dss':0.1,
        'cfk':0.1,'cfl':0.1
    }
                    # p['C0']*( 1 + p['Ca']*a**2) + p['Clv']*ylv +p['Cls']*yls + p['Csv']*(ysv-m_s_phys)+p['Css']*(yss-m_s_phys)
    # ini_val_v = {
    #     'c0': 1.0,'ca': 1.0,
    #     'clv':1.0,'cls':1.0,
    #     'csv':1.0,'css':1.0
    # }
    if rank==0:
        inp,fit_data = assemble_data(li=0,ave=1)     #0: the serial number #1: wherther use the average to calcalate.
        print(inp,fit_data)
        print("\n\n\t\t>>>>>>>>>>>>inp<<<<<<<<<<<<<<")
        for key in list(inp.keys()):
            print(key)
            print(inp[key])
        print("\n\n\t\t>>>>>>>>>>>>fit_data<<<<<<<<<<<<<<")
        for key in list(fit_data.keys()):
            print(key)
            print(fit_data[key])
        print("\n\n")
        fit_ave_v = lsqfit.nonlinear_fit(
                    data  = (inp,fit_data),                         #data to be fitted
                    fcn   = func_extrap_f_ka,                       #funcion to be fitted
                    # prior = ini_val1,
                    p0    = ini_val_v,                                #initial value without error
                    debug = True,
                    svdcut=1e-8
        )
        print(fit_ave_v.format(True))
    # exit()
    #------
    dir_res_para = []
    local_task = include.include_MPI_tool.MPI_task_distribution(statistics,mpisize)
    def fit_MPI():
        for i in local_task[rank]:
            inp,fit_data = assemble_data(li=i,ave=0)     #0: the serial number #1: wherther use the average to calcalate.
            fit_sample = lsqfit.nonlinear_fit(
                        data  = (inp,fit_data),                         #data to be fitted
                        fcn   = func_extrap_f_ka,                       #funcion to be fitted
                        # prior = ini_val1,
                        p0    = ini_val_v,                                #initial value without error
                        debug = True,
                        svdcut=1e-8
            )
            dir_res_para.append(fit_sample.p)
        if rank ==0:
            for process in range(1,mpisize):
                rev_dir = MPI_comm.recv(source=process, tag=823225)
                print(f"reseive data from rank:{process}")
                # for k in keys:
                dir_res_para.extend(rev_dir)
        else:
            MPI_comm.send(dir_res_para,dest=0,tag=823225)
        return 0
    fit_MPI()
    #------


    if rank==0:
        pickle.dump(dir_res_para,open(f"./{output_path}/func_paras_f_ka.pickle","wb"))
        print(f"save function pameters to \"./{output_path}/func_paras_f_ka.pickle\"")
        para_keys = ini_val_v.keys()
        result_para = {}
        print("\n")
        for k in para_keys:
            result_para[k] = numpy.array( [a[k].mean for a in dir_res_para] )

            print(k,":",
                "{:^15}".format( gvar.gvar( numpy.mean(result_para[k]),err_factor*numpy.std(result_para[k]) ) ),
                end=""
            )
        print("\n")


    return 0



#----------------------------------------------------------------------------------------------------------------------------
def func_fk_vs_qm(
        channel: list,
        cfg_name_arr: list,
        data_l_chifit:list , data_s_chifit:list,data_c_chifit:list,
        arr_lattice: list,
        za: any, zp:any,
        channal: list,
        sea_loc_l,sea_loc_s,
        output_path):
    from scipy.optimize import fsolve


    ##---------------------------------------------------------------------------------------------------------
    ##---------------------------------------------------------------------------------------------------------
    def plot_xy_sqm2fka(p_dir_Boost,ml_Boots, ms, alattice):
        statis = len(p_dir_Boost)
        f_ka_boots = numpy.array([100000000.0 for j in range(statis)])
        keys = list(dir_paras[0].keys())

        for i in range(statis):
            f_ka_boots[i] = func_sqm2fka_tot(
                p_single=p_dir_Boost[i],
                dir_phys=tran_data2dir(ml_Boots[i],ml_Boots[i],ms,ms,m_etaC=100,a=alattice,L=9999999)
            )
        return gvar.gvar(numpy.mean(f_ka_boots),numpy.std(f_ka_boots))
    ##---------------------------------------------------------------------------------------------------------
    def func_sqm2fka_tot( p_single, dir_phys):
        m_s_phys = 0.0976
        if dir_phys['L']>999:
            f_ka = (p_single['df'].mean+p_single['dlv'].mean*dir_phys['mlv'] + p_single['dls'].mean*dir_phys['mls'] + p_single['dsv'].mean*dir_phys['msv'] +p_single['dss'].mean*dir_phys['mss'] )\
                *(1 + p_single['cfk'].mean*(dir_phys['a']**2))
        else:
            f_ka = (p_single['df'].mean+p_single['dlv'].mean*dir_phys['mlv'] + p_single['dls'].mean*dir_phys['mls'] + p_single['dsv'].mean*dir_phys['msv'] +p_single['dss'].mean*dir_phys['mss'] )\
                *(1 + p_single['cfk'].mean*(dir_phys['a']**2) + p_single['cfl'].mean*numpy.exp(-dir_phys['m_etaC']*dir_phys['L']/0.1973) )
        return f_ka
    ##------------------------------------------------------------------------
    def func_corr_k_data(
            fka_single,
            p_single,
            dir_phys1,dir_phys2):
        fka_cor = +func_sqm2fka_tot(p_single,dir_phys1)\
                  -func_sqm2fka_tot(p_single,dir_phys2)
        return (fka_single + 1.0*fka_cor)
    ##--------------------------------------------------------------------
    def corr_fka_data_boost(  fka_1D, p_1D,  dir_phys1_1d, dir_phys2_1d   ):
        stats = fka_1D.shape[0]
        fka_boots = numpy.array([0.0 for i in range(stats)])
        fka_boots = numpy.array([
            func_corr_k_data(fka_1D[i],p_1D[i],dir_phys1_1d[i],dir_phys2_1d[i])
            for i in range(stats)
        ])
        return statistics_data(fka_boots)
    ##---------------------------------------------------------------------
    def fka_data_boost(
            p_1D,
            arr_dir):
        stats = len(p_1D)
        fka_boots = numpy.array([0.0 for i in range(stats)])
        fka_boots = numpy.array([
            func_sqm2fka_tot(p_1D[i],arr_dir[i])
            for i in range(stats)
        ])

        return statistics_data(fka_boots)
    def tran_data2dir(mlv,mls,msv,mss,m_etaC,a,L):
        dir_fka ={}
        dir_fka['msv']  = msv
        dir_fka['mss']  = mss
        dir_fka['mlv']  = mlv
        dir_fka['mls']  = mls
        dir_fka['m_etaC'] = m_etaC
        dir_fka['a']    = a
        dir_fka['L']    = L
        return dir_fka

    ##---------------------------------------------------------------------------------------------------------

    ##---------------------------------------------------------------------------------------------------------
    statistic = data_c_chifit[0][0].m_pi.shape[0]
    err_factor = (statistic/(statistic-1))**0.5


###-------
    # m_etaC = numpy.array([[[0.0]*statistic]*9]*len(channal))         #11x9x4000
    # err_m_etaC = numpy.array([[0.0]*9]*len(channal))                  #9x11
    # ave_m_etaC = numpy.array([[0.0]*9]*len(channal))                  #9x11
    # m_ls     = numpy.ones_like(m_etaC)
    # ave_m_ls = numpy.ones_like(ave_m_etaC)
    # m_lv     = numpy.ones_like(m_etaC)
    # ave_m_lv = numpy.ones_like(ave_m_etaC)
    # m_ss     = numpy.ones_like(m_etaC)
    # ave_m_ss = numpy.ones_like(ave_m_etaC)
    # m_sv     = numpy.ones_like(m_etaC)
    # ave_m_sv = numpy.ones_like(ave_m_etaC)
    # arr_a    = numpy.ones_like(m_etaC)
    # ave_arr_a= numpy.ones_like(ave_m_etaC)
    # arr_zm   = numpy.ones_like(m_etaC)
    # arr_za   = numpy.ones_like(m_etaC)
    # ave_arr_z= numpy.ones_like(ave_m_etaC)
    # f_ka = numpy.array([[[0.0]*statistic]*9]*len(channal))         #11x9x4000
    # err_f_ka = numpy.array([[0.0]*9]*len(channal))                  #9x11
    # ave_f_ka = numpy.array([[0.0]*9]*len(channal))                  #9x11

    # for ens in range(len(channal)):
    #     for i in range(3):                  #l quark circle
    #         for j in range(3):              #s quark circleFF
    #             arr_a[ens,3*i+j,:] = arr_lattice[ens,:]
    #             arr_zm[ens,3*i+j,:] = za[ens,:]/zp[ens,:]
    #             arr_za[ens,3*i+j,:] = za[ens,:]

    #             ave_arr_a[ens,3*i+j] = numpy.mean(arr_lattice[ens,:])

    #             f_ka[ens,3*i+j,:] = data_c_chifit[ens][3*i+j].f_pi[:]*(0.1973/arr_a[ens,3*i+j,:])*arr_za[ens,3*i+j,:]

    #             m_ls[ens,3*i+j,:] = data_l_chifit[ens][sea_loc_l[ens]].m_quark[:]*(0.1973/arr_a[ens,3*i+j,:])*arr_zm[ens,3*i+j,:]
    #             m_lv[ens,3*i+j,:] = data_l_chifit[ens][i].m_quark[:]*(0.1973/arr_a[ens,3*i+j,:])*arr_zm[ens,3*i+j,:]

    #             m_ss[ens,3*i+j,:] = data_s_chifit[ens][sea_loc_s[ens]].m_quark[:]*(0.1973/arr_a[ens,3*i+j,:])*arr_zm[ens,3*i+j,:]
    #             m_sv[ens,3*i+j,:] = data_s_chifit[ens][j].m_quark[:]*(0.1973/arr_a[ens,3*i+j,:])*arr_zm[ens,3*i+j,:]

    #             err_f_ka[ens,3*i+j] = err_factor*numpy.std(f_ka[ens,3*i+j,:])
    #             ave_f_ka[ens,3*i+j] = numpy.mean(f_ka[ens,3*i+j,:])

    #             ave_m_ls[ens,3*i+j] = numpy.mean(m_ls[ens,3*i+j,:])
    #             ave_m_lv[ens,3*i+j] = numpy.mean(m_lv[ens,3*i+j,:])
    #             ave_m_ss[ens,3*i+j] = numpy.mean(m_ss[ens,3*i+j,:])
    #             ave_m_sv[ens,3*i+j] = numpy.mean(m_sv[ens,3*i+j,:])

###------
    m_etaC = numpy.array([[[0.0]*statistic]*9]*len(channal))         #11x9x4000
    err_m_etaC = numpy.array([[0.0]*9]*len(channal))                  #9x11
    ave_m_etaC = numpy.array([[0.0]*9]*len(channal))                  #9x11
    m_ls     = numpy.ones_like(m_etaC)
    ave_m_ls = numpy.ones_like(ave_m_etaC)
    m_lv     = numpy.ones_like(m_etaC)
    ave_m_lv = numpy.ones_like(ave_m_etaC)
    m_ss     = numpy.ones_like(m_etaC)
    ave_m_ss = numpy.ones_like(ave_m_etaC)
    m_sv     = numpy.ones_like(m_etaC)
    ave_m_sv = numpy.ones_like(ave_m_etaC)
    arr_a    = numpy.ones_like(m_etaC)
    arr_L    = numpy.ones_like(m_etaC)
    ave_arr_a= numpy.ones_like(ave_m_etaC)
    ave_arr_L= numpy.ones_like(ave_m_etaC)
    arr_zm   = numpy.ones_like(m_etaC)
    arr_za   = numpy.ones_like(m_etaC)
    ave_arr_z= numpy.ones_like(ave_m_etaC)
    f_ka = numpy.array([[[0.0]*statistic]*9]*len(channal))         #11x9x4000
    err_f_ka = numpy.array([[0.0]*9]*len(channal))                  #9x11
    ave_f_ka = numpy.array([[0.0]*9]*len(channal))                  #9x11

    for ii in range(len(channal)):
        for i in range(3):                  #l quark circle
            for j in range(3):              #s quark circleFF
                arr_a[ii,3*i+j,:]  = arr_lattice[ii,:]
                arr_zm[ii,3*i+j,:] = za[ii,:]/zp[ii,:]
                arr_za[ii,3*i+j,:] = za[ii,:]
                arr_L[ii,3*i+j,:]  = arr_lattice[ii,:]*get_length(channal[ii])

                ave_arr_a[ii,3*i+j]= numpy.mean(arr_lattice[ii,:])
                ave_arr_L[ii,3*i+j]= numpy.mean(arr_L[ii,3*i+j,:])

                f_ka[ii,3*i+j,:]   = data_c_chifit[ii][3*i+j].f_pi[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_za[ii,3*i+j,:]

                m_etaC[ii,3*i+j,:] = data_c_chifit[ii][3*i+j].m_pi[:]*(0.1973/arr_a[ii,3*i+j,:])

                m_ls[ii,3*i+j,:]   = data_l_chifit[ii][sea_loc_l[ii]].m_quark[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_zm[ii,3*i+j,:]
                m_lv[ii,3*i+j,:]   = data_l_chifit[ii][i].m_quark[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_zm[ii,3*i+j,:]

                m_ss[ii,3*i+j,:]   = data_s_chifit[ii][sea_loc_s[ii]].m_quark[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_zm[ii,3*i+j,:]
                m_sv[ii,3*i+j,:]   = data_s_chifit[ii][j].m_quark[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_zm[ii,3*i+j,:]

                err_f_ka[ii,3*i+j] = err_factor*numpy.std(f_ka[ii,3*i+j,:])
                ave_f_ka[ii,3*i+j] = numpy.mean(f_ka[ii,3*i+j,:])

                ave_m_etaC[ii,3*i+j] = numpy.mean(m_etaC[ii,3*i+j,:])

                ave_m_ls[ii,3*i+j] = numpy.mean(m_ls[ii,3*i+j,:])
                ave_m_lv[ii,3*i+j] = numpy.mean(m_lv[ii,3*i+j,:])
                ave_m_ss[ii,3*i+j] = numpy.mean(m_ss[ii,3*i+j,:])
                ave_m_sv[ii,3*i+j] = numpy.mean(m_sv[ii,3*i+j,:])



    ##---------------------------------------------------------------------------------------------------------
    dir_paras = pickle.load(open(f"{output_path}/func_paras_f_ka.pickle","rb"))
    # print(dir_paras)
    for k in list(dir_paras[0].keys()):
        print("{:^15}".format(k),end="")
    print("")
    for k in list(dir_paras[0].keys()):
        print("{:^15}".format(statistics_data(numpy.array([dir_paras[i][k].mean for i in range(len(dir_paras))] ) )),end="")
    print("")

    arr_m_l_phy = pickle.load(open(f"{output_path}/m_l_sol.pickle","rb"))
    m_l_phy  = gvar.gvar(numpy.mean(arr_m_l_phy),numpy.std(arr_m_l_phy))
    print(m_l_phy)

    ##plot sqm vs kaon ------------------------------------------------------------------------------------
    fka_y_plot_list = []

    s_x_plot_arr   = numpy.linspace(start=0.080,stop=0.115,num=200)
    for a in [0,0.10530,0.07746,0.05187]:
        fka_y_plot_arr = numpy.array([
            plot_xy_sqm2fka(p_dir_Boost=dir_paras,ml_Boots=arr_m_l_phy,ms=s_x_plot_arr[i],alattice=a) for i in range(s_x_plot_arr.shape[0])
        ])
        fka_y_plot_list.append(fka_y_plot_arr)
    ##-------------------------------------------------------------------------------------------------------
    corr_fka = numpy.array([[gvar.gvar(0.0,0.0)]*9]*len(channal))
    # err_m_etaC = numpy.array([[0.0]*9]*len(channal))                  #9x11
    for ens in range(len(channal)):
        for i in range(3):                  #l quark circle
            for j in range(3):              #s quark circleFF
                corr_fka[ens,3*i+j] = corr_fka_data_boost(
                            fka_1D=f_ka[ens,3*i+j,:],
                            p_1D=dir_paras,
                            dir_phys1_1d = [tran_data2dir(arr_m_l_phy[k],arr_m_l_phy[k],m_sv[ens,3*i+j,k],m_sv[ens,3*i+j,k],m_etaC=1000.0,a=arr_a[ens,3*i+j,k],L=1000.0) for k in range(m_sv[ens,3*i+j,:].shape[0] )],
                            dir_phys2_1d = [tran_data2dir(m_lv[ens,3*i+j,k],m_ls[ens,3*i+j,k],m_sv[ens,3*i+j,k],m_ss[ens,3*i+j,k],m_etaC=m_etaC[ens,3*i+j,k],a=arr_a[ens,3*i+j,k],L=arr_L[ens,3*i+j,k]) for k in range(m_sv[ens,3*i+j,:].shape[0] )]
                )   #

    ##-------------------------------------------------------------------------------------------------------

    ##calculate f_K
    # for i in range(len(dir_paras)):
        # func_sqm2fka_tot()
    m_udsl_boots = pickle.load(open(f"{output_path}/m_udsl_boots.pickle",'rb'))
    f_k = fka_data_boost(
            p_1D=dir_paras,
            arr_dir = [tran_data2dir(m_udsl_boots['l'][i],m_udsl_boots['l'][i], m_udsl_boots['s'][i], m_udsl_boots['s'][i],m_etaC=1000,a=0.0,L=10000) for i in range(m_udsl_boots['s'].shape[0]) ]
    )
    print("huzhch:f_K_l",f_k)

    f_k = fka_data_boost(
        p_1D=dir_paras,
        arr_dir = [tran_data2dir(m_udsl_boots['u'][i],m_udsl_boots['l'][i], m_udsl_boots['s'][i], m_udsl_boots['s'][i],m_etaC=1000,a=0.0,L=10000) for i in range(m_udsl_boots['s'].shape[0]) ]
        )
    print("huzhch:f_K+- = ",f_k)

    f_k = fka_data_boost(
        p_1D=dir_paras,
        arr_dir = [tran_data2dir(m_udsl_boots['d'][i],m_udsl_boots['l'][i], m_udsl_boots['s'][i], m_udsl_boots['s'][i],m_etaC=1000,a=0.0,L=10000) for i in range(m_udsl_boots['s'].shape[0]) ]
    )
    print("huzhch:f_K0 = ",f_k)

    plot_fka_vs_lattice(
        channal,
        x_band1=s_x_plot_arr,y_band1_list = fka_y_plot_list,
        data_ori_s=numpy.array([[statistics_data(m_sv[ens,i,:])  for i in range(9)] for ens in range(len(channal))]),
        data_ori_k = corr_fka,
        output_path=output_path
    )



    return 0


##-------------------------------------------------------------------------------------------------------
def plot_fka_vs_lattice(
        channal,
        x_band1,y_band1_list,
        data_ori_s,data_ori_k,
        output_path
):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import style
    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    size = [0.13,0.15,0.82,0.8]       ##left,buttom, wide ,high
    ax = plt.axes(size)
    colors = ["black","red","blue","green"]
    labels = ["Continuum","a=0.105fm","a=0.0775fm","a=0.0519fm"]
    alphas = [0.1,0.05,0.05,0.1]
    for i in range(4):
        ax.fill_between(
            x_band1,
            [(a.mean-a.sdev) for a in y_band1_list[i]],
            [(a.mean+a.sdev) for a in y_band1_list[i]],
            alpha=alphas[i],
            color=colors[i],
            label=labels[i]
        )
        ax.plot(
            x_band1,
            [a.mean for a in y_band1_list[i]],
            color=colors[i],
            linewidth=3,linestyle="-",
        )
    print(data_ori_s.shape)
    print(data_ori_k.shape)
    fillstyle="none"

    ii = 0
    for ens in channal:
        if ens==0:
            color = "red"
            lab=0
        elif ens==6:
            color = "blue"
            lab=1
        elif ens==10:
            color ="green"
            fillstyle="full"
        for i in range(3):                  #l quark circle
            for j in range(3):              #s quark circleFF
                if(ens==0 and i==0 and j==0):
                    ax.errorbar(
                        data_ori_s[ii,3*i+j].mean ,data_ori_k[ii,3*i+j].mean,
                        yerr=data_ori_k[ii,3*i+j].sdev,
                        ecolor=color,
                        linewidth=0 ,elinewidth=3,
                        marker='o', markersize=10,color=color,
                        label = f"a=0.1053fm",
                        capthick=5,                                                             # Error cap width
                        capsize=5,                                                              # Error cap size
                        mew=1,
                        linestyle="none",
                        fillstyle=fillstyle
                    )
                elif(ens==6 and i==0 and j==0):
                    ax.errorbar(
                        data_ori_s[ii,3*i+j].mean ,data_ori_k[ii,3*i+j].mean,
                        yerr=data_ori_k[ii,3*i+j].sdev,
                        ecolor=color,
                        linewidth=0 ,elinewidth=3,
                        marker='o', markersize=10,color=color,
                        label = f"a=0.0775fm",
                        capthick=5,                                                             # Error cap width
                        capsize=5,                                                              # Error cap size
                        mew=1,
                        linestyle="none",
                        fillstyle=fillstyle
                    )
                elif(ens==10 and i==0 and j==0):
                    ax.errorbar(
                        data_ori_s[ii,3*i+j].mean ,data_ori_k[ii,3*i+j].mean,
                        yerr=data_ori_k[ii,3*i+j].sdev,
                        ecolor=color,
                        linewidth=0 ,elinewidth=3,
                        marker='o', markersize=10,color=color,
                        label = f"a=0.0519fm",
                        capthick=5,                                                             # Error cap width
                        capsize=5,                                                              # Error cap size
                        mew=1,
                        linestyle="none",
                        fillstyle=fillstyle
                    )
                else:
                    ax.errorbar(
                        data_ori_s[ii,3*i+j].mean ,data_ori_k[ii,3*i+j].mean,
                        yerr=data_ori_k[ii,3*i+j].sdev,
                        ecolor=color,
                        linewidth=0 ,elinewidth=3,
                        marker='o', markersize=10,color=color,
                        # label = f"a=0.0519fm",
                        capthick=5,                                                             # Error cap width
                        capsize=5,                                                              # Error cap size
                        mew=1,
                        linestyle="none",
                        fillstyle=fillstyle
                    )
        ii = ii+1



    #----------------------------------------------------------------
    plt.gca().set( xlim=(0.081, 0.113))
    # plt.gca().set( ylim=(0.441,0.539))
    leg = ax.legend(loc='upper left',
                    frameon=False,
                    fontsize=25,ncol=2)

    plt.grid(False)
    plt.xlabel(r'$m_{s}(GeV)$',fontsize=35,labelpad = 3)	# x-axis title
    plt.ylabel(r'$f_{K}$(GeV)',fontsize=35,labelpad = 3)	# x-axis title

    ax.tick_params(axis='both',colors='black'), ## Set axis colors
    ax.tick_params( which='major',
        direction='in',
        width=5,length=12) ## Set major ticks
    ax.minorticks_on()    ## Enable minor ticks
    ax.tick_params(axis="both",
        which="minor",
        direction="in",
        width=3, length=8)## Set minor ticks
    plt.xticks(fontsize=30)
    plt.yticks(numpy.linspace(start=0.14,stop=0.16,num=5),fontsize=30)
    # plt.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.gca().set( xlim=(0, 25))
    # plt.gca().set( ylim=(0, 0.13))

    ax.spines['top'].set_color('black')  # Set the 'spine' to black
    ax.spines['bottom'].set_color('black')  # Set the 'spine' to black
    ax.spines['right'].set_color('black')  # Set the 'spine' to black
    ax.spines['left'].set_color('black')  # Set the 'spine' to black

    bwith = 4 # Border width set to 2; setting the width of box as 2
    ax.spines['bottom'].set_linewidth(bwith)
    ax.spines['left'].set_linewidth(bwith)
    ax.spines['top'].set_linewidth(bwith)
    ax.spines['right'].set_linewidth(bwith)
    plt.savefig(f"{output_path}/figure/fka_vs_lattice.png")
    plt.savefig(f"{output_path}/figure/fka_vs_lattice.pdf")
    print(f"{output_path}/figure/fka_vs_lattice.png")

    return 0


