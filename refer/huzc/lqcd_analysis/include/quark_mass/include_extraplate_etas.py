import numpy
import gvar
import lsqfit
import sys
import pickle
import include.include_MPI_tool
import include.include_err4z

def get_length(ens):
    length_arr = numpy.array([24,24,32,32,48,48,32,48,32,48,48])
    return length_arr[ens]

def statistics_data(arr_1D):
    return gvar.gvar(numpy.mean(arr_1D),numpy.std(arr_1D))



def func_metas2(p,mls,msv,mss,m_etas,a,L,continueen):
    # func = (p['hls']*mls + p['hsv']*msv +p['hss']*mss )                               ##1
    # func = (p['hls']*mls + p['hls2']*(mls**2) + p['hsv']*msv +p['hss']*mss )          ##2
    # func = (p['hls']*mls +p['hls2']*numpy.log(mls) + p['hsv']*msv +p['hss']*mss )     ##3
    # func = (p['hls']*mls +p['hls2']*numpy.log(mls/mss) + p['hsv']*msv +p['hss']*mss )##4
    func = (p['hls']*mls +p['hls2']*mss*numpy.log(mls/0.00357) + p['hsv']*msv +p['hss']*mss )##5
    # func = (p['hls']*mls +p['hls2']*msv*numpy.log(mls/0.00357) + p['hsv']*msv +p['hss']*mss )##5
    # func = (p['hls']*mls +p['hls2']*mls*numpy.log(mls/0.00357) + p['hsv']*msv +p['hss']*mss )##5
    if continueen:
        return func 
    else:
        disp_corre = (1 +p['c_ma']*(a**2) +p['c_ml']*numpy.exp(-m_etas*L/0.1973))   
    return func*disp_corre 

def extraplate4etas(
        MPI_comm,
        channel: list,
        cfg_name_arr: list,
        data_l_chifit:list , data_s_chifit:list,
        arr_lattice: list,
        za: any, zp:any,
        channal: list,
        sea_loc_l,sea_loc_s,
        output_path
    )->int:
    def func_m_etas(inp, p):     ##fitting function to be fitted ----------------------------------------------------------------------------------
        func = { } 
        for i in range(len(channal)):
            ylv = inp['m_lv'][i,:]                  #9
            yls = inp['m_ls'][i,:]
            ysv = inp['m_sv'][i,:]
            yss = inp['m_ss'][i,:]   
            a   = inp['a'][i,:]   
            m_etas = inp['m_etas'][i,:]
            L   = inp['L'][i,:]

            key ='m_etas^2 in '+inp['cfg_name'][i]
            func[key] = numpy.array([0.0]*3)
            func[key] = numpy.array(func_metas2(p,yls,ysv,yss,m_etas,a,L,0))
            # func[key] = numpy.array(( p['hls']*yls +p['hls2']*numpy.log(yls) + p['hsv']*ysv +p['hss']*yss )\
                            # *(1 +p['c_ma']*(a**2) +p['c_ml']*numpy.exp(-m_etas*L/0.1973) ))
                            # *(1 + p['cmk']*(a**2) +p['cml']*numpy.exp(-m_etas*L/0.1973) ))
        return func
    #------------------------------------------------------------------------------------------------------------------------------------------------------
    def assemble_data(li,ave):                    #--------------------------------------------------------------------------------------------------------
        inp = {}
        oup = {}
        inp['cfg_name'] = cfg_name_arr
        if (ave):
            inp['m_etas2']  = (gvar.gvar(ave_m_etas,err_m_etas))**2     #11x9
            inp['m_etas']  = ave_m_etas
            inp['m_ls']    = ave_m_ls                               #11x9
            inp['m_lv']    = ave_m_lv
            inp['m_ss']    = ave_m_ss
            inp['m_sv']    = ave_m_sv
            inp['a']       = ave_arr_a
            inp['L']       = ave_arr_L 
            for i in range(len(channal)):
                key ='m_etas^2 in '+ inp['cfg_name'][i]
                oup[key]=numpy.array(inp['m_etas2'][i])                   #np.array([a**2 for a in ])   
        else:
            inp['m_etas2'] = (gvar.gvar(m_etas[:,:,li],err_m_etas))**2     #11x9
            inp['m_etas']  = m_etas[:,:,li]
            inp['m_ls']    = m_ls[:,:,li]                                #11x9
            inp['m_lv']    = m_lv[:,:,li]
            inp['m_ss']    = m_ss[:,:,li]
            inp['m_sv']    = m_sv[:,:,li]
            inp['a']       = arr_a[:,:,li]
            inp['L']       = arr_L[:,:,li] 

            
            for i in range(len(channal)):
                key ='m_etas^2 in '+ inp['cfg_name'][i]
                oup[key]=numpy.array(inp['m_etas2'][i])                   #np.array([a**2 for a in ])   
        return inp,oup

    rank    = MPI_comm.Get_rank()
    mpisize = MPI_comm.Get_size()
    statistics = data_s_chifit[0][0].m_pi.shape[0]
    err_factor = (statistics/(statistics-1))**0.5



    m_etas = numpy.array([[[0.0]*statistics]*3]*len(channal))         #11x9x4000
    err_m_etas = numpy.array([[0.0]*3]*len(channal))                  #9x11
    ave_m_etas = numpy.array([[0.0]*3]*len(channal))                  #9x11
    m_ls     = numpy.ones_like(m_etas)
    ave_m_ls = numpy.ones_like(ave_m_etas)
    m_lv     = numpy.ones_like(m_etas)
    ave_m_lv = numpy.ones_like(ave_m_etas)
    m_ss     = numpy.ones_like(m_etas)
    ave_m_ss = numpy.ones_like(ave_m_etas)
    m_sv     = numpy.ones_like(m_etas)
    ave_m_sv = numpy.ones_like(ave_m_etas)
    arr_a    = numpy.ones_like(m_etas)
    arr_L= numpy.ones_like(m_etas)
    ave_arr_a= numpy.ones_like(ave_m_etas)
    ave_arr_L= numpy.ones_like(ave_m_etas)
    arr_zm   = numpy.ones_like(m_etas)
    arr_za   = numpy.ones_like(m_etas)
    ave_arr_z= numpy.ones_like(ave_m_etas)

    for ii in range(len(channal)):
        for i in range(3):                  #l quark circle
            arr_a[ii,i,:]  = arr_lattice[ii,:]
            arr_zm[ii,i,:] = za[ii,:]/zp[ii,:]
            arr_za[ii,i,:] = za[ii,:]
            arr_L[ii,i,:]  = arr_lattice[ii,:]*get_length(channal[ii])

            ave_arr_a[ii,i]= numpy.mean(arr_lattice[ii,:])
            ave_arr_L[ii,i]= numpy.mean(arr_L[ii,i,:])

            m_etas[ii,i,:] = data_s_chifit[ii][i].m_pi[:]*(0.1973/arr_a[ii,i,:])

            m_ls[ii,i,:]   = data_l_chifit[ii][sea_loc_l[ii]].m_quark[:]*(0.1973/arr_a[ii,i,:])*arr_zm[ii,i,:]
            m_lv[ii,i,:]   = data_l_chifit[ii][i].m_quark[:]*(0.1973/arr_a[ii,i,:])*arr_zm[ii,i,:]

            m_ss[ii,i,:]   = data_s_chifit[ii][sea_loc_s[ii]].m_quark[:]*(0.1973/arr_a[ii,i,:])*arr_zm[ii,i,:]
            m_sv[ii,i,:]   = data_s_chifit[ii][i].m_quark[:]*(0.1973/arr_a[ii,i,:])*arr_zm[ii,i,:]

            ave_m_ls[ii,i] = numpy.mean(m_ls[ii,i,:])
            ave_m_lv[ii,i] = numpy.mean(m_lv[ii,i,:])
            ave_m_ss[ii,i] = numpy.mean(m_ss[ii,i,:])
            ave_m_sv[ii,i] = numpy.mean(m_sv[ii,i,:])
 
            err_m_etas[ii,i] = err_factor*numpy.std(m_etas[ii,i,:])
            ave_m_etas[ii,i] = numpy.mean(m_etas[ii,i,:])
# --------------------------------------------------------------------
# --------------------------------------------------------------------
# --------------------------------------------------------------------
    # ini_val_v = {
    #     'hls':1,
    #     'hsv':2,'hss':2,
    #     'c_ma':-5,'c_ml':1.0
    # }
           
    ini_val_v = {
        'hls':1,'hls2':1,
        'hsv':2,'hss':2,
        'c_ma':-5,'c_ml':1.0
    }
    # ini_val_v = {
    #     'hls':1,
    #     'hsv':2,'hss':2,
    #     'c_ma':-5,'c_ml':1.0
    # }
    inp,fit_data = assemble_data(li=0,ave=1)     #0: the serial number #1: wherther use the average to calcalate.
    # print(inp,fit_data)
    if rank==0:
        fit_ave_v = lsqfit.nonlinear_fit(
                    data  = (inp,fit_data),                         #data to be fitted
                    fcn   = func_m_etas,                       #funcion to be fitted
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
                        fcn   = func_m_etas,                       #funcion to be fitted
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
    if rank==0:
        pickle.dump(dir_res_para,open(f"./{output_path}/func_paras_metas.pickle","wb"))
        print(f"save function pameters to \"./{output_path}/func_paras_metas.pickle\"")
        para_keys = ini_val_v.keys() 
        result_para = {}
        print("\n")
        # print(result_para)
        for k in para_keys:
            result_para[k] = numpy.array( [a[k].mean for a in dir_res_para] )

            # print(k,":",
            #     "{:^15}".format( gvar.gvar( numpy.mean(result_para[k]),err_factor*numpy.std(result_para[k]) ) ),
            #     end=""
            # )
        print("\n")

        for k in para_keys:
            print("{:^15}".format(k),end="")
        print("")
        for k in para_keys:
            print("{:^15}".format( gvar.gvar( numpy.mean(result_para[k]),err_factor*numpy.std(result_para[k]) )) 
          ,end="")
        print("")
            
    #m_udsl_boots = pickle.load(open(f"./{output_path}/m_udsl_boots.pickle",'rb'))
    #def func_sqm2etas_tot(
    #        p_single,
    #        msv_single,mss_single,
    #        mls_single,
    #        alattice_single
    #    ):
    #    m = (
    #        ( p_single['bls'].mean*mls_single + p_single['bsv'].mean*msv_single +p_single['bss'].mean*mss_single )\
    #        #*(1 + 0*p_single['clk'].mean*mlv_single + p_single['cmk'].mean*(alattice_single**2))
    #        *(1 + p_single['cmk'].mean*(alattice_single**2))
    #        )
    #    return m**0.5
    #if rank==0:
    #    m_eta_arr = numpy.array([func_sqm2etas_tot(dir_res_para[i],m_udsl_boots['s'][i],m_udsl_boots['s'][i],m_udsl_boots['l'][i],0) for i in range(len(dir_res_para)) ])
    #    print(statistics_data(m_eta_arr))

    MPI_comm.Barrier()
    return 0

 
def solve_phys_metas(MPI_comm,output_path):
    rank    = MPI_comm.Get_rank()
    mpisize = MPI_comm.Get_size()
    if rank==0:
        m_udsl_boots = pickle.load(open(f"./{output_path}/m_udsl_boots.pickle",'rb'))
        dir_res_para=pickle.load(open(f"./{output_path}/func_paras_metas.pickle","rb"))
    #def func_sqm2etas_tot(
    #        p_single,
    #        msv_single,mss_single,
    #        mls_single,
    #        alattice_single
    #    ):
    #    m = (
    #        ( p_single['bls'].mean*mls_single + p_single['bsv'].mean*msv_single +p_single['bss'].mean*mss_single )\
    #        #*(1 + 0*p_single['clk'].mean*mlv_single + p_single['cmk'].mean*(alattice_single**2))
    #        *(1 + p_single['cmk'].mean*(alattice_single**2))
    #        )
    #    return m**0.5
        m_eta_arr = numpy.array([(func_metas2(dir_res_para[i],m_udsl_boots['l'][i],m_udsl_boots['s'][i],m_udsl_boots['s'][i], 0.6850,0,999,1)).mean**0.5  for i in range(len(dir_res_para)) ])
        # m_eta_arr = numpy.array([(i in range(len(dir_res_para)) ])
        # for i in range(len(dir_res_para)):

        print("physical eta_s mass:",statistics_data(m_eta_arr))
    return 0
   


