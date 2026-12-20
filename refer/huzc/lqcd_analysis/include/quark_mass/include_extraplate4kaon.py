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
import include.include_information_clover as info_clover
import include.include_general as general
plt.switch_backend('Agg')

def get_length(ens):
    length_arr = numpy.array([24,24,32,32,48,48,32,48,32,48,48])
    return length_arr[ens]

def statistics_data(arr_1D):
    return gvar.gvar(numpy.mean(arr_1D),numpy.std(arr_1D))


def extraplate4kaon(
        MPI_comm,
        channel: list,
        cfg_name_arr: list,
        data_l_chifit:list , data_s_chifit:list,data_k_chifit:list,
        arr_lattice: list,
        za: any, zp:any,
        channal: list,
        sea_loc_l,sea_loc_s,
        output_path,fit_type,vol_beh
    )->int:
    def func_extrap_kaon(inp, p):     ##fitting function to be fitted ----------------------------------------------------------------------------------
        clover_info = info_clover.Information_clover()
        func = { }
        for i in range(len(channal)):
            alpha = clover_info.setup['alpha'][int(i/3)]
            ylv = inp['m_lv'][i,:]                  #9
            yls = inp['m_ls'][i,:]
            ysv = inp['m_sv'][i,:]
            yss = inp['m_ss'][i,:]
            a   = inp['a'][i,:]
            m_ka = inp['m_ka'][i,:]
            m_pi = inp['m_pi'][i,:]
            L   = inp['L'][i,:]

            if fit_type=="a2":
                mcor_a =   (1 + p['cmk']*a**2)
            elif fit_type=="axalpha":
                mcor_a =   (1 + p['cmk_alpha']*a*alpha)
            elif fit_type=="a2_plus_axalpha":
                mcor_a =   (1 + p['cmk_alpha']*a*alpha + p['cmk']*a**2 )
            else:
                print(general.get_func_name(), f"there is no {fit_type} case, please check fit_type.")
                raise ValueError

            if vol_beh == "Pion":
                mcor_ml_v = ( 1 + p['clk']*ylv + p['cml']* numpy.exp(-m_pi*L/0.1973) )
            elif vol_beh =="Kaon":
                mcor_ml_v = ( 1 + p['clk']*ylv + p['cml']* numpy.exp(-m_ka*L/0.1973) )
            else:
                general.cprint(general.get_func_name,f": there is no '{vol_beh}' case, please choose 'Pion' or 'Kaon'.")
                raise ValueError
            mcor = mcor_a *mcor_ml_v

            key ='m_Ka^2 in '+inp['cfg_name'][i]
            func[key] = numpy.array([0.0]*9)
            func[key] = numpy.array( ( p['blv']*ylv+p['bls']*yls + p['bsv']*ysv +p['bss']*yss )*mcor )
                            # *(1 + p['cmk']*(a**2) +p['cml']*numpy.exp(-m_ka*L/0.1973) ))
        return func
    #------------------------------------------------------------------------------------------------------------------------------------------------------
    def assemble_data(li,ave):                    #--------------------------------------------------------------------------------------------------------
        inp = {}
        oup = {}
        inp['cfg_name'] = cfg_name_arr
        if (ave):
            inp['m_ka2']   = (gvar.gvar(ave_m_ka,err_m_ka))**2     #11x9
            # inp['m_ka2']   = (gvar.gvar(ave_m_ka,err_m_ka))**2      #11x9
            inp['f_ka']    = gvar.gvar(ave_f_ka,err_f_ka)           #11x9
            inp['m_ka']    = ave_m_ka
            inp['m_pi']    = ave_m_pi
            inp['m_ls']    = ave_m_ls                               #11x9
            inp['m_lv']    = ave_m_lv
            inp['m_ss']    = ave_m_ss
            inp['m_sv']    = ave_m_sv
            inp['a']       = ave_arr_a
            inp['L']       = ave_arr_L

            for i in range(len(channal)):
                key ='m_Ka^2 in '+ inp['cfg_name'][i]
                oup[key]=numpy.array(inp['m_ka2'][i])                   #np.array([a**2 for a in ])
        else:
            inp['m_ka2']   = (gvar.gvar(m_ka[:,:,li],err_m_ka))**2     #11x9
            inp['f_ka']    = gvar.gvar(f_ka[:,:,li],err_f_ka)             #11x9
            inp['m_ka']    = m_ka[:,:,li]
            inp['m_pi']    = m_pi[:,:,li]
            inp['m_ls']    = m_ls[:,:,li]                                #11x9
            inp['m_lv']    = m_lv[:,:,li]
            inp['m_ss']    = m_ss[:,:,li]
            inp['m_sv']    = m_sv[:,:,li]
            inp['a']       = arr_a[:,:,li]
            inp['L']       = arr_L[:,:,li]


            for i in range(len(channal)):
                # key ='f_ka in '+ inp['cfg_name'][i]
                key ='m_Ka^2 in '+ inp['cfg_name'][i]
                # oup[key]=numpy.array(inp['f_ka'][i])                   #np.array([a**2 for a in ])
                oup[key]=numpy.array(inp['m_ka2'][i])                   #np.array([a**2 for a in ])
        # inp,fit_data = assemble_chipt_data(,quark,sea_quark,aspace_arr,pi,f_pi,cfg_name)
        return inp,oup
    #------------
    rank    = MPI_comm.Get_rank()
    mpisize = MPI_comm.Get_size()
    root =(rank==0)
    if root:
        print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")

    statistics = data_k_chifit[0][0].m_pi.shape[0]
    err_factor = (statistics/(statistics-1))**0.5



    m_ka = numpy.array([[[0.0]*statistics]*9]*len(channal))         #11x9x4000
    err_m_ka = numpy.array([[0.0]*9]*len(channal))                  #9x11
    ave_m_ka = numpy.array([[0.0]*9]*len(channal))                  #9x11

    m_pi = numpy.array([[[0.0]*statistics]*9]*len(channal))         #11x9x4000
    err_m_pi = numpy.array([[0.0]*9]*len(channal))                  #9x11
    ave_m_pi = numpy.array([[0.0]*9]*len(channal))                  #9x11

    m_ls     = numpy.ones_like(m_ka)
    ave_m_ls = numpy.ones_like(ave_m_ka)
    m_lv     = numpy.ones_like(m_ka)
    ave_m_lv = numpy.ones_like(ave_m_ka)
    m_ss     = numpy.ones_like(m_ka)
    ave_m_ss = numpy.ones_like(ave_m_ka)
    m_sv     = numpy.ones_like(m_ka)
    ave_m_sv = numpy.ones_like(ave_m_ka)
    arr_a    = numpy.ones_like(m_ka)
    arr_L    = numpy.ones_like(m_ka)
    ave_arr_a= numpy.ones_like(ave_m_ka)
    ave_arr_L= numpy.ones_like(ave_m_ka)
    arr_zm   = numpy.ones_like(m_ka)
    arr_za   = numpy.ones_like(m_ka)
    ave_arr_z= numpy.ones_like(ave_m_ka)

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

                f_ka[ii,3*i+j,:]   = data_k_chifit[ii][3*i+j].f_pi[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_za[ii,3*i+j,:]

                m_ka[ii,3*i+j,:]   = data_k_chifit[ii][3*i+j].m_pi[:]*(0.1973/arr_a[ii,3*i+j,:])
                m_pi[ii,3*i+j,:]   = data_l_chifit[ii][i].m_pi[:]*(0.1973/arr_a[ii,3*i+j,:])

                m_ls[ii,3*i+j,:]   = data_l_chifit[ii][sea_loc_l[ii]].m_quark[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_zm[ii,3*i+j,:]
                m_lv[ii,3*i+j,:]   = data_l_chifit[ii][i].m_quark[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_zm[ii,3*i+j,:]

                m_ss[ii,3*i+j,:]   = data_s_chifit[ii][sea_loc_s[ii]].m_quark[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_zm[ii,3*i+j,:]
                m_sv[ii,3*i+j,:]   = data_s_chifit[ii][j].m_quark[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_zm[ii,3*i+j,:]

                err_f_ka[ii,3*i+j] = err_factor*numpy.std(f_ka[ii,3*i+j,:])
                ave_f_ka[ii,3*i+j] = numpy.mean(f_ka[ii,3*i+j,:])


                ave_m_ls[ii,3*i+j] = numpy.mean(m_ls[ii,3*i+j,:])
                ave_m_lv[ii,3*i+j] = numpy.mean(m_lv[ii,3*i+j,:])
                ave_m_ss[ii,3*i+j] = numpy.mean(m_ss[ii,3*i+j,:])
                ave_m_sv[ii,3*i+j] = numpy.mean(m_sv[ii,3*i+j,:])

                err_m_ka[ii,3*i+j] = err_factor*numpy.std(m_ka[ii,3*i+j,:])
                ave_m_ka[ii,3*i+j] = numpy.mean(m_ka[ii,3*i+j,:])

                err_m_pi[ii,3*i+j] = err_factor*numpy.std(m_pi[ii,3*i+j,:])
                ave_m_pi[ii,3*i+j] = numpy.mean(m_pi[ii,3*i+j,:])


    #--------------------------------------


    if fit_type=="a2":
        ini_val_v = {
            'blv':0.9,'bls':0.01,'bsv':2,'bss':0.2,
            'clk':10,'cmk':-5,'cml':1.0
        }
    elif fit_type=="axalpha":
        ini_val_v = {
            'blv':0.9,'bls':0.01,'bsv':2,'bss':0.2,
            'clk':10,'cmk_alpha':-5,'cml':1.0
        }
    if fit_type=="a2_plus_axalpha":
        ini_val_v = {
            'blv':0.9,'bls':0.01,'bsv':2,'bss':0.2,
            'clk':10,'cmk':-5,'cmk_alpha':-5,'cml':1.0
        }
    inp,fit_data = assemble_data(li=0,ave=1)     #0: the serial number #1: wherther use the average to calcalate.
    if rank==0:
        fit_ave_v = lsqfit.nonlinear_fit(
                    data  = (inp,fit_data),                         #data to be fitted
                    fcn   = func_extrap_kaon,                       #funcion to be fitted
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
                        fcn   = func_extrap_kaon,                       #funcion to be fitted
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
        pickle.dump(dir_res_para,open(f"./{output_path}/func_paras_mka_fit-{fit_type}_volbeh-{vol_beh}.pickle","wb"))
        print(general.get_func_name(),f":save function pameters to [./{output_path}/func_paras_mka_fit-{fit_type}_volbeh-{vol_beh}.pickle]")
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
    if root:
        print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    return 0



#----------------------------------------------------------------------------------------------------------------------------
def func_ka_vs_qm(
        MPI_comm,
        channel: list,
        cfg_name_arr: list,
        data_l_chifit:list , data_s_chifit:list,data_k_chifit:list,
        arr_lattice: list,
        za: any, zp:any,
        channal: list,
        sea_loc_l,sea_loc_s,
        output_path,fit_type,vol_beh):
    from scipy.optimize import fsolve

    def solve_uds_qm(m):
        u,d,s = m[0],m[1],m[2]
        return [
            # m_K0**2 - (p['blv']*d + p['bls']*d + p['bsv']*s +p['bss']*s )*(1 +p['clk']*d),
            # m_Kp**2 - (p['blv']*u + p['bls']*u + p['bsv']*s +p['bss']*s )*(1 +p['clk']*u),
            m_K0**2 - (p['blv']*d + p['bls']*l + p['bsv']*s +p['bss']*s )*(1 + p['clk']*d),
            m_Kp**2 - (p['blv']*u + p['bls']*l + p['bsv']*s +p['bss']*s )*(1 + p['clk']*u),
            # m_K0**2 - (p['blv']*d + p['bls']*l + p['bsv']*s +p['bss']*s ),
            # m_Kp**2 - (p['blv']*u + p['bls']*l + p['bsv']*s +p['bss']*s ),
            2*l-u-d
        ]
    ##--------------------
    def plot_xy_sqm2mk(p_dir_Boost,ml_Boots, ms, alattice_Boots):
        statis   = len(p_dir_Boost)
        mk_boots = numpy.array([100000000.0 for j in range(statis)])
        keys     = list(dir_paras[0].keys())

        for i in range(statis):
            mk_boots[i] = func_sqm2mk2_tot(
                p_single=p_dir_Boost[i],
                dir_phys=tran_data2dir(
                    ml_Boots[i],
                    ml_Boots[i],
                    ms,
                    ms,
                    10,
                    10,
                    alattice_Boots[i],
                    999999
                ),
                )
        return (gvar.gvar(numpy.mean(mk_boots),numpy.std(mk_boots)))**0.5
    ##---------------------------------------------------------------------------------------------------------
    def func_sqm2mk2_tot(p_single,dir_phys):

        if fit_type=="a2":
            mcor_a =   (1 + p_single['cmk'].mean*dir_phys['a']**2)
        elif fit_type=="axalpha":
            if dir_phys['a'] ==0.0:
                alpha=0
            elif dir_phys['a'] >0.08:
                alpha = 0.2397
            elif dir_phys['a']<0.06:
                alpha = 0.2035
            else:
                alpha = 0.2234
            mcor_a =   ( 1 + p_single['cmk_alpha'].mean * dir_phys['a']*alpha)
        elif fit_type=="a2_plus_axalpha":
            if dir_phys['a'] ==0.0:
                alpha=0
            elif dir_phys['a'] >0.08:
                alpha = 0.2397
            elif dir_phys['a']<0.06:
                alpha = 0.2035
            else:
                alpha = 0.2234
            mcor_a =   ( 1 + p_single['cmk_alpha'].mean * dir_phys['a']*alpha+ p_single['cmk'].mean*dir_phys['a']**2)
        else:
            print(general.get_func_name(), f"there is no {fit_type} case, please check fit_type.")
            raise ValueError

        if dir_phys['L']<999:
            if vol_beh == "Pion":
                mcor_ml_v = (
                              1 + p_single['clk'].mean*dir_phys['mlv']
                                + p_single['cml'].mean*numpy.exp(-dir_phys['m_pi']*dir_phys['L']/0.1973 )
                            )
            elif vol_beh =="Kaon":
                mcor_ml_v = (
                              1 + p_single['clk'].mean*dir_phys['mlv']
                                + p_single['cml'].mean*numpy.exp(-dir_phys['m_ka']*dir_phys['L']/0.1973 )
                            )
        else:
            mcor_ml_v = (  1 + p_single['clk'].mean*dir_phys['mlv'] )

        mcor = mcor_a * mcor_ml_v

        mk2 = (
            (
                p_single['blv'].mean*dir_phys['mlv']  + p_single['bls'].mean*dir_phys['mls']
              + p_single['bsv'].mean*dir_phys['msv']  + p_single['bss'].mean*dir_phys['mss']
            )\
            *mcor
        )
        return mk2
    ##--------------------
    def func_corr_k_data(
            mk_single,
            p_single,
            dir_phys1,dir_phys2
        ):
        mk2_cor = +func_sqm2mk2_tot(p_single,dir_phys1)\
                  -func_sqm2mk2_tot(p_single,dir_phys2)
        return (mk_single**2 + mk2_cor)
    ##--------------------
    def corr_mk_data_boost(mk_1D,p_1D,dir_phys1_1d,dir_phys2_1d):
        stats = mk_1D.shape[0]
        mk2_boots = numpy.array([0.0 for i in range(stats)])
        mk2_boots = numpy.array([
            # func_corr_k_data(mk_1D[i],mpi_1D[i],p_1D[i],msv_1D[i],mss_1D[i],mlv_1D[i],mls_1D[i],ml_phys_1D[i],alattice_1D[i]) for i in range(stats)
            func_corr_k_data(mk_1D[i],p_1D[i],dir_phys1_1d[i],dir_phys2_1d[i] ) for i in range(stats)
        ])
        return (statistics_data(mk2_boots))**(0.5)

    def tran_data2dir(mlv,mls,msv,mss,m_ka,m_pi,a,L):
        dir_mka ={    }
        dir_mka['mlv']  = mlv
        dir_mka['mls']  = mls
        dir_mka['msv']  = msv
        dir_mka['mss']  = mss
        dir_mka['m_ka'] = m_ka
        dir_mka['m_pi'] = m_pi
        dir_mka['a']    = a
        dir_mka['L']    = L
        return dir_mka



    ##---------------------------------------------------------------------------------------------------------

    ##---------------------------------------------------------------------------------------------------------
    rank    = MPI_comm.Get_rank()
    root = (rank==0)
    mpisize = MPI_comm.Get_size()
    if root:
        print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")

    statistics = 4000
    m_ka = numpy.array([[[0.0]*statistics]*9]*len(channal))         #11x9x4000
    err_m_ka = numpy.array([[0.0]*9]*len(channal))                  #9x11
    ave_m_ka = numpy.array([[0.0]*9]*len(channal))                  #9x11

    m_pi     = numpy.array([[[0.0]*statistics]*9]*len(channal))         #11x9x4000
    err_m_pi = numpy.array([[0.0]*9]*len(channal))                  #9x11
    ave_m_pi = numpy.array([[0.0]*9]*len(channal))                  #9x11

    m_ls     = numpy.ones_like(m_ka)
    ave_m_ls = numpy.ones_like(ave_m_ka)
    m_lv     = numpy.ones_like(m_ka)
    ave_m_lv = numpy.ones_like(ave_m_ka)
    m_ss     = numpy.ones_like(m_ka)
    ave_m_ss = numpy.ones_like(ave_m_ka)
    m_sv     = numpy.ones_like(m_ka)
    ave_m_sv = numpy.ones_like(ave_m_ka)
    arr_a    = numpy.ones_like(m_ka)
    arr_L    = numpy.ones_like(m_ka)
    ave_arr_a= numpy.ones_like(ave_m_ka)
    arr_z    = numpy.ones_like(m_ka)
    ave_arr_z= numpy.ones_like(ave_m_ka)

    mk2_ov_ms = numpy.ones_like(m_ka)
    ave_mk2_ov_ms = numpy.ones_like(ave_m_ka)

    err_factor = 1
    for ens in range(len(channal)):
        for i in range(3):                  #l quark circle
            for j in range(3):              #s quark circleFF
                arr_a[ens,3*i+j,:] = arr_lattice[ens,:]
                arr_z[ens,3*i+j,:] = za[ens,:]/zp[ens,:]

                ave_arr_a[ens,3*i+j] = numpy.mean(arr_lattice[ens,:])
                ave_arr_z[ens,3*i+j] = numpy.mean(arr_z[ens,:])
                arr_L[ens,3*i+j,:]    = arr_lattice[ens,:]*get_length(channal[ens])

                m_ka[ens,3*i+j,:] = data_k_chifit[ens][3*i+j].m_pi[:]*(0.1973/arr_a[ens,3*i+j,:])
                m_pi[ens,3*i+j,:] = data_k_chifit[ens][i].m_pi[:]*(0.1973/arr_a[ens,3*i+j,:])

                m_ls[ens,3*i+j,:] = data_l_chifit[ens][sea_loc_l[ens]].m_quark[:]*(0.1973/arr_a[ens,3*i+j,:])*arr_z[ens,3*i+j,:]
                m_lv[ens,3*i+j,:] = data_l_chifit[ens][i].m_quark[:]*(0.1973/arr_a[ens,3*i+j,:])*arr_z[ens,3*i+j,:]

                m_ss[ens,3*i+j,:] = data_s_chifit[ens][sea_loc_s[ens]].m_quark[:]*(0.1973/arr_a[ens,3*i+j,:])*arr_z[ens,3*i+j,:]
                m_sv[ens,3*i+j,:] = data_s_chifit[ens][j].m_quark[:]*(0.1973/arr_a[ens,3*i+j,:])*arr_z[ens,3*i+j,:]

                err_m_ka[ens,3*i+j] = err_factor*numpy.std(m_ka[ens,3*i+j,:])
                ave_m_ka[ens,3*i+j] = numpy.mean(m_ka[ens,3*i+j,:])

                err_m_pi[ens,3*i+j] = err_factor*numpy.std(m_pi[ens,3*i+j,:])
                ave_m_pi[ens,3*i+j] = numpy.mean(m_pi[ens,3*i+j,:])

                ave_m_ls[ens,3*i+j] = numpy.mean(m_ls[ens,3*i+j,:])
                ave_m_lv[ens,3*i+j] = numpy.mean(m_lv[ens,3*i+j,:])
                ave_m_ss[ens,3*i+j] = numpy.mean(m_ss[ens,3*i+j,:])
                ave_m_sv[ens,3*i+j] = numpy.mean(m_sv[ens,3*i+j,:])


    dir_paras_path = f"./{output_path}/func_paras_mka_fit-{fit_type}_volbeh-{vol_beh}.pickle"
    print(general.get_func_name(),":","load paras:",'[', dir_paras_path ,']')
    dir_paras = pickle.load( open(dir_paras_path,"rb") )

    for k in list(dir_paras[0].keys()):
        print("{:^15}".format(k),end="")
    print("")
    for k in list(dir_paras[0].keys()):
        print("{:^15}".format(statistics_data(numpy.array([dir_paras[i][k].mean for i in range(len(dir_paras))] ) )),end="")
    print("")

    statistic = len(dir_paras)
    print(general.get_func_name(),"<blv+bls>=",statistics_data(numpy.array([dir_paras[i]['bls'].mean + dir_paras[i]['blv'].mean for i in range(statistic) ])))
    print(general.get_func_name(),"<bsv+bss>=",statistics_data(numpy.array([dir_paras[i]['bss'].mean + dir_paras[i]['bsv'].mean for i in range(statistic) ])))
    m_K0_phy = gvar.gvar("0.49744(2)")
    # m_Kp_phy = gvar.gvar("0.49161(15)")   #old version
    m_Kp_phy = gvar.gvar("0.49144(15)")
    # m_l_phy  = gvar.gvar("0.00345(11)")
    # m_l_phy  = gvar.gvar("0.003457(49)")

    arr_m_K0_phy = numpy.random.normal(
        loc = m_K0_phy.mean , scale= m_K0_phy.sdev, size = statistic
    )
    arr_m_Kp_phy = numpy.random.normal(
        loc = m_Kp_phy.mean , scale= m_Kp_phy.sdev, size = statistic
    )

    load_para_path = f"./{output_path}/m_l_sol_fit-{fit_type}.pickle"
    print(general.get_func_name(),":load file -",'[',load_para_path,']')
    arr_m_l_phy = pickle.load(open(load_para_path,"rb"))
    m_l_phy  = gvar.gvar(numpy.mean(arr_m_l_phy),numpy.std(arr_m_l_phy))


    err_fac = (statistic/(statistic-1))**(0.5)

    u = numpy.ones((statistic))
    d = numpy.ones((statistic))
    s = numpy.ones((statistic))
    para_keys =list( dir_paras[0].keys())
    # print(para_keys)
    # ['blv','bls','bsv','bss','clk','cmk']
    p={}
    for i in range(statistic):
        m_K0 = arr_m_K0_phy[i]
        m_Kp = arr_m_Kp_phy[i]
        l    = arr_m_l_phy[i]
        for k in para_keys:
            p[k] = dir_paras[i][k].mean
        sol = fsolve(solve_uds_qm,[0.001,0.001,0.01])
        u[i],d[i],s[i] = sol[0],sol[1],sol[2]
    m_udsl_boots = {"u":u,"d":d,"s":s,"l":arr_m_l_phy}
    m_udsl_boots_path = f"./{output_path}/m_udsl_boots_fit-{fit_type}_volbeh-{vol_beh}.pickle"
    pickle.dump(m_udsl_boots,open(m_udsl_boots_path,'wb'))
    print(general.get_func_name(),f"save u,d,s mass to [{m_udsl_boots_path}]")

    print(general.get_func_name(),":"," u:",gvar.gvar(numpy.mean(u),err_fac*numpy.std(u)))
    print(general.get_func_name(),":"," d:",gvar.gvar(numpy.mean(d),err_fac*numpy.std(d)))
    print(general.get_func_name(),":"," l:",gvar.gvar(numpy.mean(arr_m_l_phy),err_fac*numpy.std(arr_m_l_phy)))
    print(general.get_func_name(),":"," s:",gvar.gvar(numpy.mean(s),err_fac*numpy.std(s)))
    print(general.get_func_name(),":"," u/d:",gvar.gvar(numpy.mean(u/d),err_fac*numpy.std(u/d)))
    print(general.get_func_name(),":"," 2s/(u+d):", gvar.gvar(numpy.mean(s/arr_m_l_phy),err_fac*numpy.std(s/arr_m_l_phy)) )

    ##plot sqm vs kaon ------------------------------------------------------------------------------------
    mk2_y_plot_list = []
    s_x_plot_arr   = numpy.linspace(start=0.080,stop=0.115,num=200)

    a_boots_ens11 = include.include_err4z.lattice_bootstrp(nB=4000,read=1,write=0)
    for a_order in [0,6,10]:
        mk2_y_plot_arr = numpy.array([
            plot_xy_sqm2mk(
                p_dir_Boost=dir_paras,
                ml_Boots=arr_m_l_phy,
                ms=s_x_plot_arr[i],
                # alattice_Boots= numpy.mean(a_boots_ens11[a_order,:])*numpy.ones_like(a_boots_ens11[a_order,:])
                alattice_Boots= a_boots_ens11[a_order,:]
            )
                for i in range(s_x_plot_arr.shape[0])
        ])
        mk2_y_plot_list.append(mk2_y_plot_arr)
    #continuun case
    mk2_y_plot_arr = numpy.array([
        plot_xy_sqm2mk(
            p_dir_Boost=dir_paras,ml_Boots=arr_m_l_phy, ms=s_x_plot_arr[i],
            alattice_Boots=numpy.zeros_like(arr_m_l_phy)
        ) for i in range(s_x_plot_arr.shape[0])
    ])
    mk2_y_plot_list.append(mk2_y_plot_arr)


    ##-------------------------------------------------------------------------------------------------------
    corr_mk = numpy.array([[gvar.gvar(0.0,0.0)]*9]*len(channal))
    for ens in range(len(channal)):
        for i in range(3):                  #l quark circle
            for j in range(3):              #s quark circleFF
                corr_mk[ens,3*i+j] = corr_mk_data_boost(
                            mk_1D=m_ka[ens,3*i+j,:],
                            p_1D=dir_paras,

                            dir_phys1_1d = [
                                tran_data2dir(
                                    arr_m_l_phy[k],
                                    arr_m_l_phy[k],
                                    m_sv[ens,3*i+j,k],
                                    m_sv[ens,3*i+j,k],
                                    m_ka=1000.0,m_pi=1000.0,
                                    a=arr_a[ens,3*i+j,k],
                                    L=10000000.0)
                                    for k in range(m_sv[ens,3*i+j,:].shape[0])
                            ],
                            dir_phys2_1d = [
                                tran_data2dir(
                                    m_lv[ens,3*i+j,k],
                                    m_ls[ens,3*i+j,k],
                                    m_sv[ens,3*i+j,k],
                                    m_ss[ens,3*i+j,k],
                                    m_ka=m_ka[ens,3*i+j,k],
                                    m_pi=m_pi[ens,3*i+j,k],
                                    a=arr_a[ens,3*i+j,k],
                                    L=arr_L[ens,3*i+j,k]
                                )
                                for k in range( m_sv[ens,3*i+j,:].shape[0] )
                            ]

                            # msv_1D=m_sv[ens,3*i+j,:],mss_1D=m_ss[ens,3*i+j,:],
                            # mlv_1D=m_lv[ens,3*i+j,:],mls_1D=m_ls[ens,3*i+j,:],
                            # ml_phys_1D=arr_m_l_phy,
                            # alattice_1D=arr_a[ens,3*i+j,:]
                )
    # print(corr_mk)




    ##-------------------------------------------------------------------------------------------------------
    plot_mk2_vs_lattice(
        channal,
        x_band1=s_x_plot_arr,y_band1_list = mk2_y_plot_list,
        data_ori_s=numpy.array([[statistics_data(m_sv[ens,i,:])  for i in range(9)] for ens in range(len(channal))]),  data_ori_k = corr_mk,
        output_path=output_path,
        fit_type=fit_type, vol_beh=vol_beh
    )
    if root:
        print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    return 0



def plot_mk2_vs_lattice(
        channal,
        x_band1,y_band1_list,
        data_ori_s,data_ori_k,
        output_path,fit_type,vol_beh
    ):
    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    size = [0.13,0.15,0.82,0.8]       ##left,buttom, wide ,high
    ax = plt.axes(size)
    colors = ["red","blue","green","black"]
    labels = ["a=0.105fm","a=0.0775fm","a=0.0519fm","Continuum"]
    lines  = [':','-.','--','-']
    alphas = [0.1,0.1,0.1,0.1]
    for i in range(4):
        ax.fill_between(
            x_band1,
            [(a.mean-a.sdev) for a in y_band1_list[i]],
            [(a.mean+a.sdev) for a in y_band1_list[i]],
            alpha=alphas[i],
            color=colors[i],
        )
        if i==3:
            ax.plot(
                x_band1,
                [a.mean for a in y_band1_list[i]],
                color=colors[i],
                linewidth=3,
                linestyle=lines[i],
                label=labels[i]
            )
        else:
            ax.plot(
                x_band1,
                [a.mean for a in y_band1_list[i]],
                color=colors[i],
                linewidth=3,
                linestyle=lines[i],
                # label=labels[i]
            )
    # print(data_ori_s.shape)
    # print(data_ori_k.shape)
    fillstyle="none"
    # for ens in (11):
    markers = ["s","^","o"]
    ii=-1
    for ens in channal[:]:
        ii=ii+1
        if ens==0:
            color = "red"
            marker = markers[0]
            lab=0
        elif ens==6:
            color = "blue"
            marker = markers[1]
            lab=1
        elif ens==10:
            color ="green"
            marker = markers[2]
            fillstyle="full"
        for i in range(3):                  #l quark circle
            for j in range(3):              #s quark circleFF

                if(ens==0 and i==0 and j==0):
                    ax.errorbar(
                        data_ori_s[ii,3*i+j].mean ,data_ori_k[ii,3*i+j].mean,
                        yerr=data_ori_k[ii,3*i+j].sdev,
                        ecolor=color,
                        linewidth=0 ,elinewidth=3,
                        marker=marker, markersize=10,color=color,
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
                        marker=marker, markersize=10,color=color,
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
                        marker=marker, markersize=10,color=color,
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
                        marker=marker, markersize=10,color=color,
                        # label = f"a=0.0519fm",
                        capthick=5,                                                             # Error cap width
                        capsize=5,                                                              # Error cap size
                        mew=1,
                        linestyle="none",
                        fillstyle=fillstyle
                    )



    #----------------------------------------------------------------
    plt.gca().set( xlim=(0.081, 0.113))
    plt.gca().set( ylim=(0.441,0.539))
    leg = ax.legend(loc='upper left',
                    frameon=False,
                    fontsize=25,ncol=1)

    plt.grid(False)
    plt.xlabel(r'$m_{s}(GeV)$',fontsize=35,labelpad = 3)	# x-axis title
    plt.ylabel(r'$m_{K}$(GeV)',fontsize=35,labelpad = 3)	# x-axis title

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
    plt.savefig(f"./{output_path}/figure/kaon_vs_lattice_fit-{fit_type}_volbeh-{vol_beh}.png")
    plt.savefig(f"./{output_path}/figure/kaon_vs_lattice_fit-{fit_type}_volbeh-{vol_beh}.pdf")
    print(general.get_func_name(),":plot kaon mass vs strange quark mass to",
            f"[./{output_path}/figure/kaon_vs_lattice_fit-{fit_type}_volbeh-{vol_beh}.png]"
    )

    return 0





##f_kaon---------------------------------------------------------------------------
def extraplate4f_ka(
        MPI_comm,
        channel: list,
        cfg_name_arr: list,
        data_l_chifit:list , data_s_chifit:list,data_k_chifit:list,
        arr_lattice: list,
        za: any, zp:any,
        channal: list,
        sea_loc_l,sea_loc_s,
        output_path,
        fit_type,
        vol_beh
    )->int:
    def func_extrap_f_ka(inp, p):     ##fitting function to be fitted ----------------------------------------------------------------------------------
        clover_info = info_clover.Information_clover()
        func = { }
        for i in range(len(channal)):
            alpha = clover_info.setup['alpha'][int(i/3)]
            ylv = inp['m_lv'][i,:]                  #9
            yls = inp['m_ls'][i,:]
            ysv = inp['m_sv'][i,:]
            yss = inp['m_ss'][i,:]
            a   = inp['a'][i,:]
            m_ka = inp['m_ka'][i,:]
            m_pi = inp['m_pi'][i,:]
            L   = inp['L'][i,:]

            if fit_type=="a2":
                mcor_a =   (1 + p['cfk']*a**2)
            elif fit_type=="axalpha":
                mcor_a =   (1 + p['cfk_alpha']*a*alpha)
            elif fit_type=="a2_plus_axalpha":
                mcor_a =   (1 + p['cfk_alpha']*a*alpha + p['cfk']*a**2)
            if vol_beh == "Pion":
                mcor_v = ( 1 + p['cfl']* numpy.exp(-m_pi*L/0.1973) )
            elif vol_beh =="Kaon":
                mcor_v = ( 1 + p['cfl']* numpy.exp(-m_ka*L/0.1973) )
            mcor = mcor_a *mcor_v

            m_s_phys=0.0976
            key ='f_ka in '+inp['cfg_name'][i]
            func[key] = numpy.array([0.0]*9)
            func[key] = numpy.array(
                ( p['df']+p['dlv']*ylv+p['dls']*yls +p['dsv']*ysv +p['dss']*yss )\
                * mcor
                # *( 1 + p['cfk']*a**2  + p['cfl']*numpy.exp(-m_ka*L/0.1973) )
            )

        return func

    def assemble_data(li,ave):                    #--------------------------------------------------------------------------------------------------------
        inp = {}
        oup = {}
        inp['cfg_name'] = cfg_name_arr
        if (ave):
            inp['f_ka']    = gvar.gvar(ave_f_ka,err_f_ka)           #11x9
            inp['m_ka']    = ave_m_ka
            inp['m_pi']    = ave_m_pi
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
            # inp['m_ka2']   = (gvar.gvar(m_ka[:,:,list],err_m_ka))**2     #11x9
            inp['f_ka']    = gvar.gvar(f_ka[:,:,li],err_f_ka)             #11x9
            inp['m_ka']    = m_ka[:,:,li]
            inp['m_pi']    = m_pi[:,:,li]
            # inp['m_ka']    = ave_m_ka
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
    root =(rank==0)
    if root:
        print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")

    statistics = data_k_chifit[0][0].m_pi.shape[0]
    err_factor = (statistics/(statistics-1))**0.5


    m_ka = numpy.array([[[0.0]*statistics]*9]*len(channal))         #11x9x4000
    err_m_ka = numpy.array([[0.0]*9]*len(channal))                  #9x11
    ave_m_ka = numpy.array([[0.0]*9]*len(channal))                  #9x11

    m_pi = numpy.array([[[0.0]*statistics]*9]*len(channal))         #11x9x4000
    err_m_pi = numpy.array([[0.0]*9]*len(channal))                  #9x11
    ave_m_pi = numpy.array([[0.0]*9]*len(channal))                  #9x11

    m_ls     = numpy.ones_like(m_ka)
    ave_m_ls = numpy.ones_like(ave_m_ka)
    m_lv     = numpy.ones_like(m_ka)
    ave_m_lv = numpy.ones_like(ave_m_ka)
    m_ss     = numpy.ones_like(m_ka)
    ave_m_ss = numpy.ones_like(ave_m_ka)
    m_sv     = numpy.ones_like(m_ka)
    ave_m_sv = numpy.ones_like(ave_m_ka)
    arr_a    = numpy.ones_like(m_ka)
    arr_L    = numpy.ones_like(m_ka)
    ave_arr_a= numpy.ones_like(ave_m_ka)
    ave_arr_L= numpy.ones_like(ave_m_ka)
    arr_zm   = numpy.ones_like(m_ka)
    arr_za   = numpy.ones_like(m_ka)
    ave_arr_z= numpy.ones_like(ave_m_ka)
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

                f_ka[ii,3*i+j,:]   = data_k_chifit[ii][3*i+j].f_pi[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_za[ii,3*i+j,:]

                m_ka[ii,3*i+j,:] = data_k_chifit[ii][3*i+j].m_pi[:]*(0.1973/arr_a[ii,3*i+j,:])

                m_ls[ii,3*i+j,:]   = data_l_chifit[ii][sea_loc_l[ii]].m_quark[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_zm[ii,3*i+j,:]
                m_lv[ii,3*i+j,:]   = data_l_chifit[ii][i].m_quark[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_zm[ii,3*i+j,:]

                m_ss[ii,3*i+j,:]   = data_s_chifit[ii][sea_loc_s[ii]].m_quark[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_zm[ii,3*i+j,:]
                m_sv[ii,3*i+j,:]   = data_s_chifit[ii][j].m_quark[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_zm[ii,3*i+j,:]

                err_f_ka[ii,3*i+j] = err_factor*numpy.std(f_ka[ii,3*i+j,:])
                ave_f_ka[ii,3*i+j] = numpy.mean(f_ka[ii,3*i+j,:])

                ave_m_ka[ii,3*i+j] = numpy.mean(m_ka[ii,3*i+j,:])

                err_m_pi[ii,3*i+j] = err_factor*numpy.std(m_pi[ii,3*i+j,:])
                ave_m_pi[ii,3*i+j] = numpy.mean(m_pi[ii,3*i+j,:])

                ave_m_ls[ii,3*i+j] = numpy.mean(m_ls[ii,3*i+j,:])
                ave_m_lv[ii,3*i+j] = numpy.mean(m_lv[ii,3*i+j,:])
                ave_m_ss[ii,3*i+j] = numpy.mean(m_ss[ii,3*i+j,:])
                ave_m_sv[ii,3*i+j] = numpy.mean(m_sv[ii,3*i+j,:])

                m_pi[ii,3*i+j,:]   = data_l_chifit[ii][i].m_pi[:]*(0.1973/arr_a[ii,3*i+j,:])
                err_m_pi[ii,3*i+j] = err_factor*numpy.std(m_pi[ii,3*i+j,:])
                ave_m_pi[ii,3*i+j] = numpy.mean(m_pi[ii,3*i+j,:])
    # if rank==0:
    #     print("ave_arr_L:\n",ave_arr_L)
    #     print("ave_m_ka\n",ave_m_ka)
    #     print(ave_arr_L*ave_m_ka/0.1973)
    # exit()
    if fit_type=="a2":
        ini_val_v = {
            'df':0.130,'dlv':0.2,'dls':0.1,'dsv':0.2,'dss':0.1,
            'cfk':0.1,'cfl':0.1,
        }
    elif fit_type=="axalpha":
        ini_val_v = {
            'df':0.130,'dlv':0.2,'dls':0.1,'dsv':0.2,'dss':0.1,
            'cfk_alpha':0.1,'cfl':0.1,
        }
    elif fit_type=="a2_plus_axalpha":
        ini_val_v = {
            'df':0.130,'dlv':0.2,'dls':0.1,'dsv':0.2,'dss':0.1,
            'cfk_alpha':0.1,'cfk':0.1,'cfl':0.1,
        }
    else:
        general.cprint(general.get_func_name,f": there is no '{vol_beh}' case, please choose 'Pion' or 'Kaon'.")
        raise ValueError
    if rank==0:
        inp,fit_data = assemble_data(li=0,ave=1)     #0: the serial number #1: wherther use the average to calcalate.
        # print(inp,fit_data)
        # print("\n\n\t\t>>>>>>>>>>>>inp<<<<<<<<<<<<<<")
        # for key in list(inp.keys()):
        #     print(key)
        #     print(inp[key])
        # print("\n\n\t\t>>>>>>>>>>>>fit_data<<<<<<<<<<<<<<")
        # for key in list(fit_data.keys()):
        #     print(key)
        #     print(fit_data[key])
        # print("\n\n")
        fit_ave_v = lsqfit.nonlinear_fit(
                    data  = (inp,fit_data),                         #data to be fitted
                    fcn   = func_extrap_f_ka,                       #funcion to be fitted
                    # prior = ini_val1,
                    p0    = ini_val_v,                                #initial value without error
                    debug = True,
                    svdcut=1e-8
        )
        print(fit_ave_v.format(True))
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
        paras_f_ka_path = f"./{output_path}/func_paras_f_ka_fit-{fit_type}_volbeh-{vol_beh}.pickle"
        pickle.dump(dir_res_para,open(paras_f_ka_path,"wb"))
        print(general.get_func_name(),f":save function pameters of decay cons vs quark mass to [{paras_f_ka_path}]")
        para_keys = ini_val_v.keys()
        result_para = {}
        print("\n")
        print(general.get_func_name(),f":the parameters is as follows:")
        for k in para_keys:
            result_para[k] = numpy.array( [a[k].mean for a in dir_res_para] )

            print(k,":",
                "{:^15}".format( gvar.gvar( numpy.mean(result_para[k]),err_factor*numpy.std(result_para[k]) ) ),
                end=""
            )
        print("\n")

    if root:
        print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
        print("\n")

    return 0



#----------------------------------------------------------------------------------------------------------------------------
def func_fk_vs_qm(
        channel: list,
        cfg_name_arr: list,
        data_l_chifit:list , data_s_chifit:list,data_k_chifit:list,
        arr_lattice: list,
        za: any, zp:any,
        channal: list,
        sea_loc_l,sea_loc_s,
        output_path,
        fit_type,
        vol_beh
        ):
    from scipy.optimize import fsolve


    def func_sqm2fka_tot( p_single, dir_phys):

        if fit_type=="a2":
            mcor_a =   (1 + p_single['cfk'].mean*dir_phys['a']**2)
        elif fit_type=="axalpha":
            if dir_phys['a'] ==0.0:
                alpha=0
            elif dir_phys['a'] >0.08:
                alpha = 0.2397
            elif dir_phys['a']<0.06:
                alpha = 0.2035
            else:
                alpha = 0.2234
            mcor_a =   ( 1 + p_single['cfk_alpha'].mean*dir_phys['a']*alpha)
        elif fit_type=="a2_plus_axalpha":
            if dir_phys['a'] ==0.0:
                alpha=0
            elif dir_phys['a'] >0.08:
                alpha = 0.2397
            elif dir_phys['a']<0.06:
                alpha = 0.2035
            else:
                alpha = 0.2234
            mcor_a =   ( 1 + p_single['cfk_alpha'].mean*dir_phys['a']*alpha + p_single['cfk'].mean*dir_phys['a']**2)
        else:
            print(general.get_func_name(), f"there is no {fit_type} case, please check fit_type.")
            raise ValueError

        if dir_phys['L']<999:
            if vol_beh == "Pion":
                mcor_v = ( 1 + p_single['cfl'].mean*numpy.exp(-dir_phys['m_pi']*dir_phys['L']/0.1973 )  )
            elif vol_beh =="Kaon":
                mcor_v = ( 1 + p_single['cfl'].mean*numpy.exp(-dir_phys['m_ka']*dir_phys['L']/0.1973 ) )
        else:
            mcor_v = 1

        mcor = mcor_a * mcor_v

        m_s_phys = 0.0976
        f_ka = ( p_single['df'].mean+p_single['dlv'].mean*dir_phys['mlv'] + p_single['dls'].mean*dir_phys['mls'] + p_single['dsv'].mean*dir_phys['msv'] +p_single['dss'].mean*dir_phys['mss'] )\
                    *mcor
        # if dir_phys['L']>999:
        #     f_ka = (p_single['df'].mean+p_single['dlv'].mean*dir_phys['mlv'] + p_single['dls'].mean*dir_phys['mls'] + p_single['dsv'].mean*dir_phys['msv'] +p_single['dss'].mean*dir_phys['mss'] )\
        #             *mcor
        #         # *(1 + p_single['cfk'].mean*(dir_phys['a']**2))
        # else:
        #     f_ka = (p_single['df'].mean+p_single['dlv'].mean*dir_phys['mlv'] + p_single['dls'].mean*dir_phys['mls'] + p_single['dsv'].mean*dir_phys['msv'] +p_single['dss'].mean*dir_phys['mss'] )\
        #         *(1 + p_single['cfk'].mean*(dir_phys['a']**2) + p_single['cfl'].mean*numpy.exp(-dir_phys['m_ka']*dir_phys['L']/0.1973) )
        return f_ka   ##---------------------------------------------------------------------------------------------------------
    ##---------------------------------------------------------------------------------------------------------
    def plot_xy_sqm2fka(p_dir_Boost,ml_Boots, ms, alattice):
        statis = len(p_dir_Boost)
        f_ka_boots = numpy.array([100000000.0 for j in range(statis)])
        keys = list(dir_paras[0].keys())

        for i in range(statis):
            f_ka_boots[i] = func_sqm2fka_tot(
                p_single=p_dir_Boost[i],
                dir_phys=tran_data2dir(
                    ml_Boots[i],
                    ml_Boots[i],
                    ms,
                    ms,
                    m_ka=1000,m_pi=1000,
                    a=alattice,
                    L=9999999)
            )
        return gvar.gvar(numpy.mean(f_ka_boots),numpy.std(f_ka_boots))
    ##---------------------------------------------------------------------------------------------------------
    ##------------------------------------------------------------------------
    def func_corr_k_data(
            fka_single,
            p_single,
            dir_phys1,dir_phys2
        ):
        fka_cor = +func_sqm2fka_tot(p_single,dir_phys1)\
                  -func_sqm2fka_tot(p_single,dir_phys2)
        return (fka_single + 1.0*fka_cor)
    ##--------------------------------------------------------------------
    def corr_fka_data_boost(  fka_1D, p_1D,  dir_phys1_1d, dir_phys2_1d   ):
        stats = fka_1D.shape[0]
        # fka_boots = numpy.array([0.0 for i in range(stats)])
        fka_boots = numpy.array([
            func_corr_k_data(fka_1D[i],p_1D[i],dir_phys1_1d[i],dir_phys2_1d[i])
            for i in range(stats)
        ])
        return statistics_data(fka_boots)
    ##---------------------------------------------------------------------
    def fka_data_boost(p_1D,arr_dir):
        stats = len(p_1D)
        fka_boots = numpy.array([0.0 for i in range(stats)])
        fka_boots = numpy.array([
            func_sqm2fka_tot(p_1D[i],arr_dir[i])
            for i in range(stats)
        ])
        return statistics_data(fka_boots)

    def fka_data_boost_arr(p_1D,arr_dir):
        stats = len(p_1D)
        fka_boots = numpy.array([0.0 for i in range(stats)])
        fka_boots = numpy.array([
            func_sqm2fka_tot(p_1D[i],arr_dir[i])
            for i in range(stats)
        ])
        return fka_boots

    def tran_data2dir(mlv,mls,msv,mss,m_ka,m_pi,a,L):
        dir_fka ={}
        dir_fka['msv']  = msv
        dir_fka['mss']  = mss
        dir_fka['mlv']  = mlv
        dir_fka['mls']  = mls
        dir_fka['m_ka'] = m_ka
        dir_fka['m_pi'] = m_pi
        dir_fka['a']    = a
        dir_fka['L']    = L
        return dir_fka

    ##---------------------------------------------------------------------------------------------------------

    ##---------------------------------------------------------------------------------------------------------
    print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    statistic = data_k_chifit[0][0].m_pi.shape[0]
    err_factor = (statistic/(statistic-1))**0.5

###------
    m_ka = numpy.array([[[0.0]*statistic]*9]*len(channal))         #11x9x4000
    err_m_ka = numpy.array([[0.0]*9]*len(channal))                  #9x11
    ave_m_ka = numpy.array([[0.0]*9]*len(channal))                  #9x11
    m_ls     = numpy.ones_like(m_ka)
    ave_m_ls = numpy.ones_like(ave_m_ka)
    m_lv     = numpy.ones_like(m_ka)
    ave_m_lv = numpy.ones_like(ave_m_ka)
    m_ss     = numpy.ones_like(m_ka)
    ave_m_ss = numpy.ones_like(ave_m_ka)
    m_sv     = numpy.ones_like(m_ka)
    ave_m_sv = numpy.ones_like(ave_m_ka)
    arr_a    = numpy.ones_like(m_ka)
    arr_L    = numpy.ones_like(m_ka)
    ave_arr_a= numpy.ones_like(ave_m_ka)
    ave_arr_L= numpy.ones_like(ave_m_ka)
    arr_zm   = numpy.ones_like(m_ka)
    arr_za   = numpy.ones_like(m_ka)
    ave_arr_z= numpy.ones_like(ave_m_ka)
    f_ka = numpy.array([[[0.0]*statistic]*9]*len(channal))         #11x9x4000
    err_f_ka = numpy.array([[0.0]*9]*len(channal))                  #9x11
    ave_f_ka = numpy.array([[0.0]*9]*len(channal))                  #9x11

    m_pi = numpy.array([[[0.0]*statistic]*9]*len(channal))         #11x9x4000
    err_m_pi = numpy.array([[0.0]*9]*len(channal))                  #9x11
    ave_m_pi = numpy.array([[0.0]*9]*len(channal))                  #9x11

    for ii in range(len(channal)):
        for i in range(3):                  #l quark circle
            for j in range(3):              #s quark circleFF
                arr_a[ii,3*i+j,:]  = arr_lattice[ii,:]
                arr_zm[ii,3*i+j,:] = za[ii,:]/zp[ii,:]
                arr_za[ii,3*i+j,:] = za[ii,:]
                arr_L[ii,3*i+j,:]  = arr_lattice[ii,:]*get_length(channal[ii])

                ave_arr_a[ii,3*i+j]= numpy.mean(arr_lattice[ii,:])
                ave_arr_L[ii,3*i+j]= numpy.mean(arr_L[ii,3*i+j,:])

                f_ka[ii,3*i+j,:]   = data_k_chifit[ii][3*i+j].f_pi[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_za[ii,3*i+j,:]

                m_ka[ii,3*i+j,:]   = data_k_chifit[ii][3*i+j].m_pi[:]*(0.1973/arr_a[ii,3*i+j,:])
                ave_m_ka[ii,3*i+j] = numpy.mean(m_ka[ii,3*i+j,:])
                ave_m_ka[ii,3*i+j] = numpy.mean(m_ka[ii,3*i+j,:])

                m_pi[ii,3*i+j,:]   = data_l_chifit[ii][i].m_pi[:]*(0.1973/arr_a[ii,3*i+j,:])
                err_m_pi[ii,3*i+j] = err_factor*numpy.std(m_pi[ii,3*i+j,:])
                ave_m_pi[ii,3*i+j] = numpy.mean(m_pi[ii,3*i+j,:])

                m_ls[ii,3*i+j,:]   = data_l_chifit[ii][sea_loc_l[ii]].m_quark[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_zm[ii,3*i+j,:]
                m_lv[ii,3*i+j,:]   = data_l_chifit[ii][i].m_quark[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_zm[ii,3*i+j,:]

                m_ss[ii,3*i+j,:]   = data_s_chifit[ii][sea_loc_s[ii]].m_quark[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_zm[ii,3*i+j,:]
                m_sv[ii,3*i+j,:]   = data_s_chifit[ii][j].m_quark[:]*(0.1973/arr_a[ii,3*i+j,:])*arr_zm[ii,3*i+j,:]

                err_f_ka[ii,3*i+j] = err_factor*numpy.std(f_ka[ii,3*i+j,:])
                ave_f_ka[ii,3*i+j] = numpy.mean(f_ka[ii,3*i+j,:])


                ave_m_ls[ii,3*i+j] = numpy.mean(m_ls[ii,3*i+j,:])
                ave_m_lv[ii,3*i+j] = numpy.mean(m_lv[ii,3*i+j,:])
                ave_m_ss[ii,3*i+j] = numpy.mean(m_ss[ii,3*i+j,:])
                ave_m_sv[ii,3*i+j] = numpy.mean(m_sv[ii,3*i+j,:])



    ##---------------------------------------------------------------------------------------------------------
    paras_fka_path = f"./{output_path}/func_paras_f_ka_fit-{fit_type}_volbeh-{vol_beh}.pickle"
    dir_paras = pickle.load(open(paras_fka_path,"rb"))
    print(general.get_func_name(),f"read paras_fka_path:[{paras_fka_path}] ")
    for k in list(dir_paras[0].keys()):
        print("{:^15}".format(k),end="")
    print("")
    for k in list(dir_paras[0].keys()):
        print("{:^15}".format(statistics_data(numpy.array([dir_paras[i][k].mean for i in range(len(dir_paras))] ) )),end="")
    print("")

    load_para_path = f"./{output_path}/m_l_sol_fit-{fit_type}.pickle"
    print(general.get_func_name(),f":load file:[{load_para_path}]")
    arr_m_l_phy = pickle.load(open(load_para_path,"rb"))
    m_l_phy  = gvar.gvar(numpy.mean(arr_m_l_phy),numpy.std(arr_m_l_phy))
    print(general.get_func_name(),"physical light quark mass:",m_l_phy)

    ##plot sqm vs kaon ------------------------------------------------------------------------------------
    fka_y_plot_list = []

    s_x_plot_arr   = numpy.linspace(start=0.080,stop=0.115,num=200)
    for a in [0.10530,0.07746,0.05187,0]:
        fka_y_plot_arr = numpy.array([
            plot_xy_sqm2fka(
                p_dir_Boost=dir_paras,
                ml_Boots=arr_m_l_phy,
                ms=s_x_plot_arr[i],
                alattice=a) for i in range(s_x_plot_arr.shape[0])
        ])
        fka_y_plot_list.append(fka_y_plot_arr)
    ##-------------------------------------------------------------------------------------------------------
    corr_fka = numpy.array([[gvar.gvar(0.0,0.0)]*9]*len(channal))
    # err_m_ka = numpy.array([[0.0]*9]*len(channal))                  #9x11
    for ens in range(len(channal)):
        for i in range(3):                  #l quark circle
            for j in range(3):              #s quark circleFF
                corr_fka[ens,3*i+j] = corr_fka_data_boost(
                            fka_1D=f_ka[ens,3*i+j,:],
                            p_1D=dir_paras,
                            dir_phys1_1d = [
                                tran_data2dir(
                                    arr_m_l_phy[k],
                                    arr_m_l_phy[k],
                                    m_sv[ens,3*i+j,k],
                                    m_sv[ens,3*i+j,k],
                                    m_ka=1000.0,m_pi=1000.0,
                                    a=arr_a[ens,3*i+j,k],L=1000.0
                                )
                                for k in range(m_sv[ens,3*i+j,:].shape[0])
                            ],
                            dir_phys2_1d = [
                                tran_data2dir(
                                    m_lv[ens,3*i+j,k],
                                    m_ls[ens,3*i+j,k],
                                    m_sv[ens,3*i+j,k],
                                    m_ss[ens,3*i+j,k],
                                    m_ka=m_ka[ens,3*i+j,k],
                                    m_pi=m_pi[ens,3*i+j,k],
                                    a=arr_a[ens,3*i+j,k],L=arr_L[ens,3*i+j,k]
                                )
                                for k in range(m_sv[ens,3*i+j,:].shape[0] )
                            ]
                )   #

    ##-------------------------------------------------------------------------------------------------------
    m_udsl_boots_path = f"./{output_path}/m_udsl_boots_fit-{fit_type}_volbeh-{vol_beh}.pickle"
    m_udsl_boots = pickle.load(open(m_udsl_boots_path,'rb'))
    print(general.get_func_name(),f":read m_udsl_boots data from [{m_udsl_boots_path}]")
    f_k = fka_data_boost(
            p_1D=dir_paras,
            arr_dir = [
                tran_data2dir(
                    m_udsl_boots['l'][i],
                    m_udsl_boots['l'][i],
                    m_udsl_boots['s'][i],
                    m_udsl_boots['s'][i],
                    m_ka=1000, m_pi=1000,
                    a=0.0,L=10000)  for i in range(m_udsl_boots['s'].shape[0]) ]
    )
    print(general.get_func_name(),":f_K_l",f_k)

    f_k = fka_data_boost(
        p_1D=dir_paras,
        arr_dir = [
            tran_data2dir(
                m_udsl_boots['u'][i],
                m_udsl_boots['l'][i],
                m_udsl_boots['s'][i],
                m_udsl_boots['s'][i],
                m_ka=1000,m_pi=1000,
                a=0.0,L=10000
            ) for i in range(m_udsl_boots['s'].shape[0]) ]
        )
    f_k_boots = fka_data_boost_arr(
        p_1D=dir_paras,
        arr_dir = [
            tran_data2dir(
                m_udsl_boots['u'][i],
                m_udsl_boots['l'][i],
                m_udsl_boots['s'][i],
                m_udsl_boots['s'][i],
                m_ka=1000,m_pi=1000,
                a=0.0,L=10000
            ) for i in range(m_udsl_boots['s'].shape[0]) ]
        )
    print(general.get_func_name(),f":read F_\pi data from [{output_path}/F_pi_sol_fit-{fit_type}.pickle]")
    f_pi_sol_boost = (2**0.5)*pickle.load(open(f"{output_path}/F_pi_sol_fit-{fit_type}.pickle",'rb'))
    general.cprint(
        general.get_func_name(),
        ":f_K+- = ",f_k,
        ";f_K+-/f\pi=", statistics_data(f_k_boots/f_pi_sol_boost)
    )

    f_k = fka_data_boost(
        p_1D=dir_paras,
        arr_dir = [
            tran_data2dir(
                m_udsl_boots['d'][i],
                m_udsl_boots['l'][i],
                m_udsl_boots['s'][i],
                m_udsl_boots['s'][i],
                m_ka=1000, m_pi=1000,
                a=0.0,L=10000) for i in range(m_udsl_boots['s'].shape[0]) ]
    )
    print(general.get_func_name(),":f_K0 = ",f_k)

    plot_fka_vs_lattice(
        channal,
        x_band1=s_x_plot_arr,y_band1_list = fka_y_plot_list,
        data_ori_s=numpy.array([[statistics_data(m_sv[ens,i,:])  for i in range(9)] for ens in range(len(channal))]),
        data_ori_k = corr_fka,
        output_path=output_path,
        fit_type=fit_type,
        vol_beh=vol_beh
    )


    print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    return 0


##-------------------------------------------------------------------------------------------------------
def plot_fka_vs_lattice(
        channal,
        x_band1,y_band1_list,
        data_ori_s,data_ori_k,
        output_path,
        fit_type,
        vol_beh
):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import style
    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    size = [0.13,0.15,0.82,0.8]       ##left,buttom, wide ,high
    ax = plt.axes(size)
    colors = ["red","blue","green","black"]
    labels = ["a=0.105fm","a=0.0775fm","a=0.0519fm","Continuum"]
    lines  = [':','-.','--','-']
    alphas = [0.1,0.1,0.1,0.1]
    for i in range(4):
        ax.fill_between(
            x_band1,
            [(a.mean-a.sdev) for a in y_band1_list[i]],
            [(a.mean+a.sdev) for a in y_band1_list[i]],
            alpha=alphas[i],
            color=colors[i],
        )
        if i==3:
            ax.plot(
                x_band1,
                [a.mean for a in y_band1_list[i]],
                color=colors[i],
                linewidth=3,
                linestyle=lines[i],
                label=labels[i]
            )
        else:
            ax.plot(
                x_band1,
                [a.mean for a in y_band1_list[i]],
                color=colors[i],
                linewidth=3,
                linestyle=lines[i],
                # label=labels[i]
            )

    print(data_ori_s.shape)
    print(data_ori_k.shape)
    fillstyle="none"
    markers = ["s","^","o"]

    ii = 0
    for ens in channal:
        if ens==0:
            color = "red"
            marker = markers[0]
            lab=0
        elif ens==6:
            color = "blue"
            marker = markers[1]
            lab=1
        elif ens==10:
            color ="green"
            marker = markers[2]
            fillstyle="full"
        for i in range(3):                  #l quark circle
            for j in range(3):              #s quark circleFF
                if(ens==0 and i==0 and j==0):
                    ax.errorbar(
                        data_ori_s[ii,3*i+j].mean ,data_ori_k[ii,3*i+j].mean,
                        yerr=data_ori_k[ii,3*i+j].sdev,
                        ecolor=color,
                        linewidth=0 ,elinewidth=3,
                        marker=marker, markersize=10,color=color,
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
                        marker=marker, markersize=10,color=color,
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
                        marker=marker, markersize=10,color=color,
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
                        marker=marker, markersize=10,color=color,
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
                    fontsize=25,
                    ncol=1)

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
    figure_path = f"{output_path}/figure/fka_vs_lattice_fit-{fit_type}_volbeh-{vol_beh}.png"
    plt.savefig(figure_path)
    plt.savefig(f"{output_path}/figure/fka_vs_lattice_fit-{fit_type}_volbeh-{vol_beh}.pdf")
    print(general.get_func_name(),f"plot Kaon decay cons vs strange quark mass to [{figure_path}]")

    # print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    return 0


