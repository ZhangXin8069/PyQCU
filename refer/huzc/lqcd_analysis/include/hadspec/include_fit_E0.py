import numpy as np,numpy
import gvar as gv,gvar
import lsqfit
import include.include_general as general
from include.MPI.include_MPI_tool import MPI_task_distribution

def proper_chi2_win4twopt_fit_pall( 
        comm,
        fited_data,corr_matrix,
        time_strt, time_end, 
        func, assemble_fit_data_func, 
        r_chi, ini_val
    ):
##the funcion be used to find a proper windows for any function
    rank = comm.Get_rank()
    mpisize = comm.Get_size()

    if rank==0:
        time = fited_data.shape[0]
    else:
        time =0
    time = comm.bcast(time,root=0)
    t_ary = np.array(range(time))
    

    min_interval = 10
    task = {'order':[], 'win':[]}
    i=0
    for win_start in range(time_strt,time_end-min_interval):
        for win_end in range(time_strt+min_interval,time_end):
            if ( win_end-win_start>=min_interval ):
                task['order'].append(i)
                task['win'].append(np.array([win_start,win_end]))
                i=i+1

    loc_task = MPI_task_distribution((task['order'][-1]+1),mpisize,rank)
    def solve_fit():
        array_chi2=[]
        for i in loc_task:
            win_start = task['win'][i][0]
            win_end = task['win'][i][1]
            [t_data,solved_data] = assemble_fit_data_func(t_ary,fited_data,corr_matrix,win_start,win_end)
            try:
                fit = lsqfit.nonlinear_fit(
                    data  = (t_data , solved_data),         #data to be fitted
                    fcn   = func,                             #funcion to be fitted
                    # prior = ini_val,
                    p0    = ini_val,                               #initial value without error
                    debug = True
                    )
                array_chi2.append(fit.chi2/fit.dof) 
            except Exception:
                print(f"proper_chi2_win4twopt_fit_pall:{task['order'][i]}----fit badly")
                array_chi2.append('none')
        return array_chi2

    array_chi2 = solve_fit()
    if (rank==0):
        for process in range(1, mpisize):
            array_chi2 = array_chi2 + comm.recv(source=process, tag=823445)
    else:
        comm.send( array_chi2, dest=0, tag=823445 )

    # i=0
    win=[]
    if (rank==0):
        min_chi2 = array_chi2[0]
        win = task['win'][0]
        for i in range(1,len(task['order'])):
            if (array_chi2[i]!='none'):
                if ( array_chi2[i] < r_chi ):   
                    if( (min_chi2>r_chi)  or\
                        (min_chi2<r_chi)  and (task['win'][i][1] -task['win'][i][0] ) > (win[1] -win[0]) ):
                        min_chi2 = array_chi2[i]
                        win = task['win'][i]

                elif ( array_chi2[i]<min_chi2 ):
                    min_chi2= array_chi2[i]
                    win = task['win'][i]
    # exit()
    win = comm.bcast(win,root=0)
    if rank==0:
        print(f"proper_chi2_win4twopt_fit_pall: chi2=={min_chi2} return window {win[0],win[1]}")
    return win[0],win[1]

##############----------------------------------------------------------------------------------------------------


def fit_e0_1state():
    def ft_mdls_1E(t,thalf, p):     ##fitting function to be fitted
        mdls = {}
        mdls['c2pt'] = (p['zwp']/p['m_pi']) * np.exp(-p['m_pi']*timehalf)\
            *np.cosh(p['m_pi']*(t-timehalf))
        return mdls
 
    def ft_mdls_2E(t_dctnry, p):     ##fitting function to be fitted
        mdls = {}
        mdls['c2pt'] = (p['zwp']/p['m_pi']) * np.exp(-p['m_pi']*timehalf) * np.cosh(p['m_pi']*(t-timehalf))\
                        +p['c1']*np.exp(-p['E1']*timehalf)*np.cosh(p['E1']*(t-timehalf))
        return mdls

def fit_2E_pall(
        comm, tpc_PP_wp,
        fit_windows_start,
        fit_windows_end,rq_chi2
    ):

    # func_name="joint_fit_jack_2E_pall:"
    rank    = comm.Get_rank()
    mpisize = comm.Get_size()
    tpc_PP_wp = comm.bcast(tpc_PP_wp,root=0)
    resample_type = tpc_PP_wp.resample_type
    ## mpi

    func_name= general.get_func_name()
    if (rank ==0):                  
        general.cprint(f"{func_name}")

    def assemble_non_joint_func(t,data,cov_data,t0,tf):
        t_arr = {'c2pt': t[t0:tf]}
        if (fit_correlation):
            fit_data_arr = {'c2pt': gv.gvar(data[t0:tf], cov_data[t0:tf, t0:tf])}
        else:
            fit_data_arr = {'c2pt': gv.gvar(data[t0:tf], cov_data[t0:tf])}
        return t_arr,fit_data_arr

    def ft_mdls_1E(t_dctnry, p):     
        mdls = {}
        t   = t_dctnry['c2pt']
        mdls['c2pt'] = (p['zwp']/p['E0']) * np.exp(-p['E0']*timehalf) * np.cosh(p['E0']*(t-timehalf))
        return mdls

    def ft_mdls_2E(t_dctnry, p):     ##fitting function to be fitted
        mdls = {}
        t   = t_dctnry['c2pt']
        mdls['c2pt'] = (p['zwp']/p['E0']) * np.exp(-p['E0']*timehalf) * np.cosh(p['E0']*(t-timehalf))\
                    +p['c1']*np.exp(-p['E1']*timehalf)*np.cosh(p['E1']*(t-timehalf))
        return mdls


    time = 0
    if (resample_type =='Jackknife'):
        numb_conf     = tpc_PP_wp.jack_cfunc_re.shape[0]
        err_factor    = np.sqrt(numb_conf-1)
        r_cfunc_PP_wp = tpc_PP_wp.jack_cfunc_re
    elif (resample_type =='Bootstrap'):
        numb_conf     = tpc_PP_wp.btstrp_cfunc_re.shape[0]
        err_factor    = np.sqrt(numb_conf/(numb_conf-1))
        r_cfunc_PP_wp = tpc_PP_wp.btstrp_cfunc_re
    else:
        print(f"{func_name}I don't know what's the resample style {resample_type}")
        exit()

    time = r_cfunc_PP_wp.shape[1]                             #the size of time slice
    t_arr = np.array(range(time))
    timehalf = time//2

    if (resample_type =='Jackknife'):
        numb_conf     = tpc_PP_wp.jack_cfunc_re.shape[0]
        err_factor    = np.sqrt(numb_conf-1)
        r_cfunc_PP_wp = tpc_PP_wp.jack_cfunc_re
    elif (resample_type =='Bootstrap'):
        numb_conf     = tpc_PP_wp.btstrp_cfunc_re.shape[0]
        err_factor    = np.sqrt(numb_conf/(numb_conf-1))
        r_cfunc_PP_wp = tpc_PP_wp.btstrp_cfunc_re
    else:
        print(f"{func_name}: I don't know what's the resample style {resample_type}")
        exit()

    fit_correlation=1
    joint_data = {}
    joint_data = creat_fit_data(fit_correlation,r_cfunc_PP_wp,err_factor)

    if (rank==0):
        print(f"{func_name}first step, find the proper windows for one state energy fitting.")
    comm.Barrier()
    print(assemble_non_joint_func)

    [t_start_1E,t_end_1E] = proper_chi2_win4twopt_fit_pall(
        comm,
        fited_data=joint_data['mean'],  corr_matrix=joint_data['cov'],
        time_strt=fit_windows_start,    time_end=fit_windows_end,
        func=ft_mdls_1E,                assemble_fit_data_func=assemble_non_joint_func,
        r_chi=1.5,                      ini_val={ 'E0':1.0,'zwp':0.1 }
    )

    if (rank==0):
        print(f"{func_name}second step, fit the one state function to get ground state energy and matrix element.")
    comm.Barrier()
    tsep_dctnry,date_tpc = assemble_non_joint_func(
        t_arr,joint_data['mean'],joint_data['cov'],t_start_1E,t_end_1E
    )
    # if (rank==0):                                                
    fit_1e = lsqfit.nonlinear_fit(
        data  = (tsep_dctnry, date_tpc),                #data to be fitted
        fcn   = ft_mdls_1E,                             #funcion to be fitted
        p0 = { 'E0':1.0,'zwp':0.1 },
        debug = True,
        svdcut= 1e-8
    )
    if (rank==0):
        print(f"{func_name}:",fit_1e.format(True))
    if (rank==0):
        print(f"{func_name}:thrid step, find the proper windows for the 2 states fitting.")
    comm.Barrier()

    ini_val_2E  = {
        'zwp':fit_1e.p['zwp'].mean,
        'E0':fit_1e.p['E0'].mean,
        'c1': 100,  
        'E1': fit_1e.p['E0'].mean+0.3
    }      #initial

    [t_start_2E,t_end_2E] = proper_chi2_win4twopt_fit_pall(
        comm,
        fited_data=joint_data['mean'],  corr_matrix=joint_data['cov'],
        time_strt=fit_windows_start,    time_end=fit_windows_end,
        func=ft_mdls_2E,                assemble_fit_data_func=assemble_non_joint_func,
        r_chi=1.2,                      ini_val=ini_val_2E
    )
    if (rank==0):
        print(f"{func_name}fourth step,  find the proper windows for the joint-fitting.")
    comm.Barrier()

    tsep_dctnry,date_tpc = assemble_non_joint_func(
        t_arr,joint_data['mean'],joint_data['cov'],t_start_2E,t_end_2E
    )                                             
    fit_2e = lsqfit.nonlinear_fit(
        data  = (tsep_dctnry, date_tpc),                #data to be fitted
        fcn   = ft_mdls_2E,                             #funcion to be fitted
        p0 = ini_val_2E,
        debug = True,
        svdcut= 1e-8
    )
    if (rank==0):
        print(f"{func_name}:",fit_2e.format(True))
#     exit()
#     if (rank==0):
#             print(f"{func_name}fifth step, fit the joint function to get ground state and exciting energy and matrix element.")
#     comm.Barrier()

#     t_arr = np.array(range(3*time))
#     ini_val2E_joint = {  
#         'E0': fit_2e.p['E0'].mean,
#         'zwp' : fit_2e.p['zwp'].mean,
#         'c1'  : fit_2e.p['c1'].mean,
#         'E1'  : fit_2e.p['E1'].mean,
#     }

#     def assemble_fit_data_joint_func_temp(t_ary,fited_data,corr_matrix,win_start,win_end):
#         return assemble_fit_data_joint_func(t_ary,fited_data,corr_matrix,win_start,win_end,time,resample_type)
    
#     [t_start_joint,t_end_joint] = proper_chi2_win4twopt_fit_pall(
#         comm,
#         fited_data=joint_data['mean'],  corr_matrix=joint_data['cov'],
#         time_strt=fit_windows_start,    time_end=fit_windows_end,
#         func=fit_joint_function_2E,     assemble_fit_data_func=assemble_fit_data_joint_func_temp,
#         r_chi=rq_chi2,                  ini_val=ini_val2E_joint
#     )
#     if (rank==0):
#         print(f"{func_name}fifth step, fit the joint function to get preview parameters.")
#     comm.Barrier()

#     tsep_dctnry,date_tpc = assemble_fit_data_joint_func(t_arr,joint_data['mean'],joint_data['cov'],
#                                                         t_start_joint,t_end_joint,time,fit_correlation)
#     fit_joint_ave = lsqfit.nonlinear_fit(
#         data   = (tsep_dctnry, date_tpc),                #data to be fitted
#         fcn   = fit_joint_function_2E,                             #funcion to be fitted
#         # prior = ini_val1,
#         p0    = ini_val2E_joint,
#         debug = True,
#         svdcut= 1e-8
#     )
#     if (rank==0):
#         print(f"{func_name}:",fit_joint_ave.format(True))
#     if (abs(fit_joint_ave.p['m_pi'].mean-fit_joint_ave.p['E1'].mean)<0.05):
#         print(f"{func_name}error: fit wrong!abs(fit_joint.p['m_pi'].mean-fit_joint.p['E1'].mean)<0.05")
#         exit()


#     if (rank==0):
#         print(f"{func_name}fit the ever sample with the proper windows and previews parameters")
#     ini_val_samples = {
#                         'm_pi':fit_joint_ave.p['m_pi'].mean,
#                         'zwp':fit_joint_ave.p['zwp'].mean,
#                         'c1': fit_joint_ave.p['c1'].mean,
#                         'E1': fit_joint_ave.p['E1'].mean,
#                         'm_q':fit_joint_ave.p['m_q'].mean,
#                         'f_pi':fit_joint_ave.p['f_pi'].mean,
#                         'b1':fit_joint_ave.p['b1'].mean,
#                         'b2':fit_joint_ave.p['b2'].mean}
#     loc_task =MPI_task_distribution(num_task=joint_data['sample'].shape[0],size=mpisize)

#     def excute_fit():
#         for i in loc_task[rank]:
#             tsep_dctnry,date_tpc = assemble_fit_data_joint_func(
#                                         t_arr,joint_data['sample'][i,:],joint_data['cov'],
#                                         t_start_joint,t_end_joint,time,fit_correlation
#             )
#             fit = lsqfit.nonlinear_fit(
#                 data  = (tsep_dctnry , date_tpc),         #data to be fitted
#                 fcn   = fit_joint_function_2E,                             #funcion to be fitted
#                 # prior = ini_val_samples,                            #initial value with error
#                 p0 = ini_val_samples,                               #initial value without error
#                 debug = True,
#                 svdcut= 1e-8
#             )
#             para=fit.p
#             para['chi2'] = fit.chi2/fit.dof
#             fit_result.append(para)
#         return 0
#     fit_result=[]
#     excute_fit()
#     if (rank==0):
#         for process in range(1, mpisize):
#             if (loc_task[process]!='none'):
#                 fit_result = fit_result + comm.recv(source=process, tag=245123562)
#     else:
#         if (loc_task[rank]!='none'):
#             comm.send( fit_result, dest=0, tag=245123562 )
# ##collect the fitting result parameters.
#     if (rank==0):
#         arr_m_pi = np.array([fit_result[i]['m_pi'].mean for i in range(len(fit_result))])
#         m_pi = gv.gvar(np.mean(arr_m_pi),err_factor*np.std(arr_m_pi))

#         arr_m_q = np.array([fit_result[i]['m_q'].mean for i in range(len(fit_result))])
#         m_q = gv.gvar(np.mean(arr_m_q),err_factor*np.std(arr_m_q))

#         arr_zwp = np.array([fit_result[i]['zwp'].mean for i in range(len(fit_result))])
#         zwp = gv.gvar(np.mean(arr_zwp),err_factor*np.std(arr_zwp))

#         arr_f_pi = np.array([fit_result[i]['f_pi'].mean for i in range(len(fit_result))])
#         f_pi = gv.gvar(np.mean(arr_f_pi),err_factor*np.std(arr_f_pi))

#         arr_E1 = np.array([fit_result[i]['E1'].mean for i in range(len(fit_result))])
#         E1 = gv.gvar(np.mean(arr_E1),err_factor*np.std(arr_E1))

#         arr_c1 = np.array([fit_result[i]['c1'].mean for i in range(len(fit_result))])
#         c1 = gv.gvar(np.mean(arr_c1),err_factor*np.std(arr_c1))

#         arr_b1 = np.array([fit_result[i]['b1'].mean for i in range(len(fit_result))])
#         b1 = gv.gvar(np.mean(arr_b1),err_factor*np.std(arr_b1))

#         arr_b2 = np.array([fit_result[i]['b2'].mean for i in range(len(fit_result))])
#         b2 = gv.gvar(np.mean(arr_b2),err_factor*np.std(arr_b2))
#         # print(arr_b2)

#         arr_chi2 = np.array([fit_result[i]['chi2'] for i in range(len(fit_result))])
#         # print(arr_chi2)
#         chi2 = gv.gvar(fit_joint_ave.chi2/fit_joint_ave.dof,((len(fit_result))/(len(fit_result)-1))**(1/2)*np.std(arr_chi2))


# ##effective mass 
#         tl = np.linspace(start=(t_start_joint),stop=(t_end_joint-1),num=10*(t_end_joint-t_start_joint))
#         print("func--x:",tl)
#         func2pt = np.array([[0.0]*tl.shape[0]]*len(arr_m_pi))
#         for i in range(len(arr_m_pi)):
#             para = {'m_pi': arr_m_pi[i],'m_q':arr_m_q[i],'zwp':arr_zwp[i],'f_pi':arr_f_pi[i],'E1':arr_E1[i],'c1':arr_c1[i],'b1':arr_b1[i],'b2':arr_b2[i]}
#             func2pt[i,:] = fit_joint_ave.fcn({'c2pt':tl},para)['joint']
# ##result
#         result = {
#             'p0':{'m_pi':m_pi,'m_q':m_q,'zwp':zwp,'f_pi':f_pi,'E1':E1,'c1':c1,'b1':b1,'b2':b2},
#             'chi2':chi2,
#             'fit_ave':fit_joint_ave,
#             'windows':[t_start_joint,t_end_joint],
#             'func2pt':func2pt,
#             'functl':tl
#             }
#         print(result['p0'])
    # exit()

    comm.Barrier()
    if (rank==0):
        return 0
    else:
        return {}

def creat_fit_data(fit_correlation,c2pt,err_factor):

    fit_data    = {'sample':[], 'mean':[], 'cov':[]}
    numb_conf   = c2pt.shape[0]
    t_len       = c2pt.shape[1]

    if (fit_correlation):       #correlated fit
        pp_wp_jack     = np.array([[404.404]*t_len]*numb_conf)
        pp_wp_ave      = np.array([404.404]*t_len)

        fit_data['sample'] = np.array([[404.404]*(t_len)]*numb_conf)
        fit_data['mean']   = np.array([404.404]*(t_len))

        for t in range(1,t_len):
            for cfg in range(numb_conf):
                pp_wp_jack[cfg,t] = c2pt[cfg,t]
            pp_wp_ave[t] = np.mean(c2pt[:,t])
        cov_pp_wp = ( (numb_conf-1) * np.cov(np.transpose(pp_wp_jack,axes=(1,0))) ) 
   
        for t in range(t_len):
            fit_data['sample'][:,t]   = pp_wp_jack[:,t]
            fit_data['mean'][t] = np.mean( fit_data['sample'][:,t],axis=0 )

        fit_data['cov'] = ( err_factor**2 * np.cov(np.transpose(fit_data['sample'],axes=(1,0))) )

    else:           #uncorrelated fit
        pp_wp_jack     = np.array([[404.404]*t_len]*numb_conf)
        pp_wp_ave      = np.array([404.404]*t_len)
        d_AP_jack      = np.array([[404.404]*t_len]*numb_conf)
        d_AP_ave       = np.array([404.404]*t_len)
        ratio_pw_jack  = np.array([[404.404]*t_len]*numb_conf)
        ratio_pw_ave   = np.array([404.404]*t_len)

        fit_data['sample'] = np.array([[404.404]*(3*t_len)]*numb_conf)
        fit_data['mean'] = np.array([404.404]*(3*t_len))

        for t in range(1,t_len):
            for cfg in range(numb_conf):
                pp_wp_jack[cfg,t] = c2pt[cfg,t]
            pp_wp_ave[t] = np.mean(pp_wp_jack[:,t])
        cov_pp_wp = np.sqrt(numb_conf/(numb_conf-1)) * np.std(pp_wp_jack,axis=0)

        for t in range(1,t_len-1):
            for cfg in range(numb_conf):
                d_AP_jack[cfg,t] = (r_cfunc_AP_wp[cfg,t-1]-r_cfunc_AP_wp[cfg,t+1])/c2pt[cfg,t]
            d_AP_ave[t] = np.mean(d_AP_jack[:,t])
        cov_d_AP = np.sqrt(numb_conf/(numb_conf-1)) * np.std(d_AP_jack,axis=0)

        for t in range(1,t_len):
            for cfg in range(numb_conf):
                ratio_pw_jack[cfg,t] = (c2pt[cfg,t]/r_cfunc_PP_ww[cfg,t])**(1/2)
            ratio_pw_ave[t] = np.mean(ratio_pw_jack[:,t])
        cov_ratio_pw = np.sqrt(numb_conf/(numb_conf-1)) * np.std(ratio_pw_jack,axis=0)
    
        for t in range(t_len):
            fit_data['sample'][:,t]   = pp_wp_jack[:,t]
            fit_data['mean'][t] = np.mean( fit_data['sample'][:,t],axis=0 )

            fit_data['sample'][:,t+t_len]     = d_AP_jack[:,t]
            fit_data['mean'][t+t_len]   = np.mean( fit_data['sample'][:,t+t_len],axis=0 )

            fit_data['sample'][:,t+2*t_len]   = ratio_pw_jack[:,t]
            fit_data['mean'][t+2*t_len] = np.mean( fit_data['sample'][:,t+2*t_len],axis=0 )

        fit_data['cov'] = err_factor * np.std(joint_data['sample'],axis=0)
        

    return fit_data

