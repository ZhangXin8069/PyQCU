import numpy as np
import gvar as gv
import lsqfit
# from include.include_MPI_tool import MPI_task_distribution
from include.MPI.include_MPI_tool import MPI_task_distribution
import include.include_object as object
from timeit import default_timer as timer
import gc


##-------------------------------------------------------------------------------------------------------------------------------------
##-------------------------------------------------------------------------------------------------------------------------------------
def assemble_fit_data_joint_func(t_ary,data,cov_data,t0,tf,time,fit_correlation):
    tsep = {
            'c2pt': np.hstack((t_ary[t0:tf], t_ary[(t0+time):(tf+time)], t_ary[(t0+2*time):(tf+2*time)]))
                }
    if (fit_correlation):
        date_3func ={
            'joint':  gv.gvar(
                np.hstack((
                        data[t0 : tf],
                        data[(t0+time):(tf+time)],
                        data[(t0+2*time):(tf+2*time)]
                            )) ,
                np.vstack(( 
                        np.hstack((
                            cov_data[t0:tf, t0:tf],                    cov_data[t0:tf, (t0+time):(tf+time)],                   cov_data[t0:tf,(t0+2*time):(tf+2*time)] 
                                    )),
                        np.hstack((
                            cov_data[(t0+time):(tf+time), t0:tf],      cov_data[(t0+time):(tf+time), (t0+time):(tf+time)],     cov_data[(t0+time):(tf+time),(t0+2*time):(tf+2*time)] 
                                    )),
                        np.hstack((
                            cov_data[(t0+2*time):(tf+2*time), t0:tf],  cov_data[(t0+2*time):(tf+2*time), (t0+time):(tf+time)], cov_data[(t0+2*time):(tf+2*time),(t0+2*time):(tf+2*time)] 
                                    ))
                            ))
                                )
                            }
        # normal_matrix = np.eye(3*time)
        # dia_cov = np.zeros_like(normal_matrix)
        # date_3func ={
        #     'joint':  gv.gvar(
        #         np.hstack((
        #                 data[t0 : tf],
        #                 data[(t0+time):(tf+time)],
        #                 data[(t0+2*time):(tf+2*time)]
        #                     )) ,
        #         np.vstack(( 
        #                 np.hstack((
        #                     cov_data[t0:tf, t0:tf],                    dia_cov[t0:tf, (t0+time):(tf+time)],                   dia_cov[t0:tf,(t0+2*time):(tf+2*time)] 
        #                             )),
        #                 np.hstack((
        #                     dia_cov[(t0+time):(tf+time), t0:tf],      cov_data[(t0+time):(tf+time), (t0+time):(tf+time)],     dia_cov[(t0+time):(tf+time),(t0+2*time):(tf+2*time)] 
        #                             )),
        #                 np.hstack((
        #                     dia_cov[(t0+2*time):(tf+2*time), t0:tf],  dia_cov[(t0+2*time):(tf+2*time), (t0+time):(tf+time)],  cov_data[(t0+2*time):(tf+2*time),(t0+2*time):(tf+2*time)] 
        #                             ))
        #                     ))
        #                         )
        #                     }

        # for i in range(dia_cov.shape[0]):
        #     dia_cov[i,i] = cov_data[i,i]
        # date_3func ={
        #     'joint':  gv.gvar(
        #         np.hstack((
        #                 data[t0 : tf],
        #                 data[(t0+time):(tf+time)],
        #                 data[(t0+2*time):(tf+2*time)]
        #                     )) ,
        #         np.vstack(( 
        #                 np.hstack((
        #                     dia_cov[t0:tf, t0:tf],                    normal_matrix[t0:tf, (t0+time):(tf+time)],                   normal_matrix[t0:tf,(t0+2*time):(tf+2*time)] 
        #                             )),
        #                 np.hstack((
        #                     normal_matrix[(t0+time):(tf+time), t0:tf],      cov_data[(t0+time):(tf+time), (t0+time):(tf+time)],     cov_data[(t0+time):(tf+time),(t0+2*time):(tf+2*time)] 
        #                             )),
        #                 np.hstack((
        #                     normal_matrix[(t0+2*time):(tf+2*time), t0:tf],  cov_data[(t0+2*time):(tf+2*time), (t0+time):(tf+time)], cov_data[(t0+2*time):(tf+2*time),(t0+2*time):(tf+2*time)] 
        #                             ))
        #                     ))
        #                         )
        #                     } 
    else:
        cov_data_1D = np.array([cov_data[i] for i in range(cov_data.shape[0])])
        date_3func ={
            'joint':  gv.gvar(
                np.hstack((
                    data[t0 : tf],
                    data[(t0+time):(tf+time)],
                    data[(t0+2*time):(tf+2*time)]
                            )) ,
                np.hstack((
                    cov_data_1D[t0:tf],cov_data_1D[(t0+time):(tf+time)],cov_data_1D[(t0+2*time):(tf+2*time)] 
                            ))
            )
        }
    return tsep,date_3func

##-------------------------------------------------------------------------------------------------------------------------------------
##-------------------------------------------------------------------------------------------------------------------------------------
def creat_joint_data(fit_correlation,
                    r_cfunc_PP_wp,r_cfunc_AP_wp,r_cfunc_PP_ww,
                    err_factor):

    joint_data = {'sample':[], 'mean':[], 'cov':[]}
    numb_conf  = r_cfunc_PP_wp.shape[0]
    time       = r_cfunc_PP_wp.shape[1]

    if (fit_correlation):
        pp_wp_jack     = np.array([[404.404]*time]*numb_conf)
        pp_wp_ave      = np.array([404.404]*time)
        d_AP_jack      = np.array([[404.404]*time]*numb_conf)
        d_AP_ave       = np.array([404.404]*time)
        ratio_pw_jack  = np.array([[404.404]*time]*numb_conf)
        ratio_pw_ave   = np.array([404.404]*time)

        joint_data['sample'] = np.array([[404.404]*(3*time)]*numb_conf)
        joint_data['mean']   = np.array([404.404]*(3*time))

        for t in range(1,time):
            for cfg in range(numb_conf):
                pp_wp_jack[cfg,t] = r_cfunc_PP_wp[cfg,t]
            pp_wp_ave[t] = np.mean(pp_wp_jack[:,t])
        cov_pp_wp = ( (numb_conf-1) * np.cov(np.transpose(pp_wp_jack,axes=(1,0))) ) 

        for t in range(1,time-1):
            for cfg in range(numb_conf):
                d_AP_jack[cfg,t] = (r_cfunc_AP_wp[cfg,t-1]-r_cfunc_AP_wp[cfg,t+1])/r_cfunc_PP_wp[cfg,t]
            d_AP_ave[t] = np.mean(d_AP_jack[:,t])
        cov_d_AP = ( (numb_conf-1) * np.cov( np.transpose(d_AP_jack,axes=(1,0)) ) ) 

        for t in range(1,time):
            for cfg in range(numb_conf):
                ratio_pw_jack[cfg,t] = (r_cfunc_PP_wp[cfg,t]/r_cfunc_PP_ww[cfg,t])**(1/2)
            ratio_pw_ave[t] = np.mean(ratio_pw_jack[:,t])
        cov_ratio_pw = ( (numb_conf-1) * np.cov(np.transpose(ratio_pw_jack,axes=(1,0))) )
    
        for t in range(time):
            # for cfg in range(numb_conf):
            joint_data['sample'][:,t]   = pp_wp_jack[:,t]
            joint_data['mean'][t] = np.mean( joint_data['sample'][:,t],axis=0 )

            joint_data['sample'][:,t+time]     = d_AP_jack[:,t]
            joint_data['mean'][t+time]   = np.mean( joint_data['sample'][:,t+time],axis=0 )

            joint_data['sample'][:,t+2*time]   = ratio_pw_jack[:,t]
            joint_data['mean'][t+2*time] = np.mean( joint_data['sample'][:,t+2*time],axis=0 )

        joint_data['cov'] = ( err_factor**2 * np.cov(np.transpose(joint_data['sample'],axes=(1,0))) )

    else:
        pp_wp_jack     = np.array([[404.404]*time]*numb_conf)
        pp_wp_ave      = np.array([404.404]*time)
        d_AP_jack      = np.array([[404.404]*time]*numb_conf)
        d_AP_ave       = np.array([404.404]*time)
        ratio_pw_jack  = np.array([[404.404]*time]*numb_conf)
        ratio_pw_ave   = np.array([404.404]*time)

        joint_data['sample'] = np.array([[404.404]*(3*time)]*numb_conf)
        joint_data['mean'] = np.array([404.404]*(3*time))

        for t in range(1,time):
            for cfg in range(numb_conf):
                pp_wp_jack[cfg,t] = r_cfunc_PP_wp[cfg,t]
            pp_wp_ave[t] = np.mean(pp_wp_jack[:,t])
        cov_pp_wp = np.sqrt(numb_conf/(numb_conf-1)) * np.std(pp_wp_jack,axis=0)

        for t in range(1,time-1):
            for cfg in range(numb_conf):
                d_AP_jack[cfg,t] = (r_cfunc_AP_wp[cfg,t-1]-r_cfunc_AP_wp[cfg,t+1])/r_cfunc_PP_wp[cfg,t]
            d_AP_ave[t] = np.mean(d_AP_jack[:,t])
        cov_d_AP = np.sqrt(numb_conf/(numb_conf-1)) * np.std(d_AP_jack,axis=0)

        for t in range(1,time):
            for cfg in range(numb_conf):
                ratio_pw_jack[cfg,t] = (r_cfunc_PP_wp[cfg,t]/r_cfunc_PP_ww[cfg,t])**(1/2)
            ratio_pw_ave[t] = np.mean(ratio_pw_jack[:,t])
        cov_ratio_pw = np.sqrt(numb_conf/(numb_conf-1)) * np.std(ratio_pw_jack,axis=0)
    
        for t in range(time):
            joint_data['sample'][:,t]   = pp_wp_jack[:,t]
            joint_data['mean'][t] = np.mean( joint_data['sample'][:,t],axis=0 )

            joint_data['sample'][:,t+time]     = d_AP_jack[:,t]
            joint_data['mean'][t+time]   = np.mean( joint_data['sample'][:,t+time],axis=0 )

            joint_data['sample'][:,t+2*time]   = ratio_pw_jack[:,t]
            joint_data['mean'][t+2*time] = np.mean( joint_data['sample'][:,t+2*time],axis=0 )

        joint_data['cov'] = err_factor * np.std(joint_data['sample'],axis=0)
        

    return joint_data




##-----------------------------------------------------------------------------------------------------
##-----------------------------------------------------------------------------------------------------
def joint_fit(tpc_PP_wp,tpc_PP_ww,tpc_AP_wp,time_strt, time_end,z_p,z_a):
    print0("excuting: fit2pt_jack.py")

    def ft_mdls_1E(t_dctnry, p):     ##fitting function to be fitted
        mdls = {}
        t   = t_dctnry['c2pt']
        mdls['c2wp'] = (p['zwp']/p['m_pi']) * np.exp(-p['m_pi']*timehalf) * np.cosh(p['m_pi']*(t-timehalf))
        return mdls

    def fit_joint_function(t_dctnry, p):
        func = {'joint':[]}
        for t in t_dctnry['c2pt']:
            if (t<time):
                func['joint'].append( p['zwp']/p['m_pi'] * np.exp(-timehalf * p['m_pi']) * np.cosh(p['m_pi']*(t-timehalf)) )
            elif((t<2*time)):
                func['joint'].append(4*(zp/za) * (np.sinh(p['m_pi'])/p['m_pi']) * p['m_q'])         #quark mass
            else:
                func['joint'].append(p['f_pi']*(p['m_pi']**2)/( 2*zp*p['m_q']*p['zwp']**(1/2) ))
        return func

    # def fit_joint_function(t_dctnry, p):
    #     func = {}
    #     # for t in t_dctnry['c2pt']:
    #     t = t_dctnry['c2pt']
    #     func['c2wp'] = (p['zwp']/p['m_pi'] *np.exp(-timehalf * p['m_pi']) * np.cosh(p['m_pi']*((t-timehalf))))
    #     func['A4P']  = (4*(zp/za) * (np.sinh(p['m_pi'])/p['m_pi']) * p['m_q'] + 0*t)
    #     func['ratio']= (p['f_pi']*(p['m_pi']**2)/( 2*zp*p['m_q']*p['zwp']**(1/2) ) + 0*t)
    #     return func

    print0("joint_fit:I am read the joint data;")
    ax_confg=0
    ax_time=1
    numb_conf = tpc_PP_wp.jack_cfunc_re.shape[ax_confg]       #number of configuration.
    time = tpc_PP_wp.jack_cfunc_re.shape[ax_time]                             #the size of time slice
    timehalf = time//2
    za = z_a.mean
    zp = z_p.mean
    
    pp_wp_jack = np.array([[404.404]*time]*numb_conf)
    pp_wp_ave  = np.array([404.404]*time)
    for t in range(1,time):
        for cfg in range(numb_conf):
            pp_wp_jack[cfg,t] = tpc_PP_wp.jack_cfunc_re[cfg,t]
        pp_wp_ave[t] = np.mean(pp_wp_jack[:,t])
    cov_pp_wp = ( (numb_conf-1) * np.cov(np.transpose(pp_wp_jack,axes=(1,0))) ) 

    d_AP_jack = np.array([[404.404]*time]*numb_conf)
    d_AP_ave = np.array([404.404]*time)
    for t in range(1,time-1):
        for cfg in range(numb_conf):
            d_AP_jack[cfg,t] = (tpc_AP_wp.jack_cfunc_re[cfg,t-1]-tpc_AP_wp.jack_cfunc_re[cfg,t+1])/tpc_PP_wp.jack_cfunc_re[cfg,t]
        d_AP_ave[t] = np.mean(d_AP_jack[:,t])
    cov_d_AP = ( (numb_conf-1) * np.cov( np.transpose(d_AP_jack,axes=(1,0)) ) ) 

    ratio_pw_jack = np.array([[404.404]*time]*numb_conf)
    ratio_pw_ave = np.array([404.404]*time)
    for t in range(1,time):
        for cfg in range(numb_conf):
            ratio_pw_jack[cfg,t] = (tpc_PP_wp.jack_cfunc_re[cfg,t]/tpc_PP_ww.jack_cfunc_re[cfg,t])**(1/2)
        ratio_pw_ave[t] = np.mean(ratio_pw_jack[:,t])
    cov_ratio_pw = ( (numb_conf-1) * np.cov(np.transpose(ratio_pw_jack,axes=(1,0))) ) 


    joint_data     = np.array([[404.404]*(3*time)]*numb_conf)
    joint_data_ave = np.array([404.404]*(3*time))
    for t in range(time):
        # for cfg in range(numb_conf):
        joint_data[:,t]   = pp_wp_jack[:,t]
        joint_data_ave[t] = np.mean( joint_data[:,t],axis=0 )

        joint_data[:,t+time]     = d_AP_jack[:,t]
        joint_data_ave[t+time]   = np.mean( joint_data[:,t+time],axis=0 )

        joint_data[:,t+2*time]   = ratio_pw_jack[:,t]
        joint_data_ave[t+2*time] = np.mean( joint_data[:,t+2*time],axis=0 )

#fitting function to be fitted
    cov_joint_data = ( (numb_conf-1) * np.cov(np.transpose(joint_data,axes=(1,0))) )


    print("joint_fit:fit 2pc to get m_pi and z_wp")
    t_ary = np.array(range(time))
    tsep_dctnry = {'c2pt': t_ary[time_strt:time_end]}
    date_tpc = {'c2wp':  gv.gvar(pp_wp_ave[time_strt : time_end], cov_pp_wp[time_strt:time_end,time_strt:time_end])}
    # date_tpc = {'c2wp':  gv.gvar(pp_wp_ave[time_strt : time_end], cov_pp_wp[time_strt:time_end,time_strt:time_end])}
    ini_val1 = gv.gvar( { 'm_pi':'0.1(2.0)','zwp':'10(100)' } )#,'za':za,'zp':zp
    fit = lsqfit.nonlinear_fit(
                        data  = (tsep_dctnry , date_tpc),         #data to be fitted
                        fcn   = ft_mdls_1E,                             #funcion to be fitted
                        prior = ini_val1,
                        # p0    = ini_val2,                               #initial value without error
                        debug = True,
                        svdcut= 1e-8
                        )
    print( fit.format(True) )


    print("joint_fit:fit joint fit")
    t_ary = np.array(range(3*time))
    #local correlate
    # tsep_dctnry = {'c2pt': t_ary[time_strt:time_end]}
    # date_3func = {
    #                 'c2wp':  gv.gvar(pp_wp_ave[time_strt : time_end], cov_pp_wp[time_strt:time_end,time_strt:time_end]),
    #                 'A4P':   gv.gvar(d_AP_ave[time_strt : time_end], cov_d_AP[time_strt:time_end,time_strt:time_end]), 
    #                 'ratio': gv.gvar(ratio_pw_ave[time_strt : time_end], cov_ratio_pw[time_strt:time_end,time_strt:time_end]) 
    #             }

    #total correlate
    tsep_dctnry = {'c2pt': np.hstack((t_ary[time_strt:time_end], t_ary[(time_strt+time):(time_end+time)], t_ary[(time_strt+2*time):(time_end+2*time)]))}
    date_3func = {
                  'joint': gv.gvar( 
                              np.hstack((joint_data_ave[time_strt : time_end],
                                        joint_data_ave[(time_strt+time):(time_end+time)],
                                        joint_data_ave[(time_strt+2*time):(time_end+2*time)])),
                              np.vstack(( np.hstack((cov_joint_data[time_strt:time_end, time_strt:time_end],                    cov_joint_data[time_strt:time_end, (time_strt+time):(time_end+time)],                   cov_joint_data[time_strt:time_end,(time_strt+2*time):(time_end+2*time)] )),
                                          np.hstack((cov_joint_data[(time_strt+time):(time_end+time), time_strt:time_end],      cov_joint_data[(time_strt+time):(time_end+time), (time_strt+time):(time_end+time)],     cov_joint_data[(time_strt+time):(time_end+time),(time_strt+2*time):(time_end+2*time)] )),
                                          np.hstack((cov_joint_data[(time_strt+2*time):(time_end+2*time), time_strt:time_end],  cov_joint_data[(time_strt+2*time):(time_end+2*time), (time_strt+time):(time_end+time)], cov_joint_data[(time_strt+2*time):(time_end+2*time),(time_strt+2*time):(time_end+2*time)] ))
                                        )) 

                              )
                }
    ini_val2 = gv.gvar( {'m_pi': gv.gvar(fit.p['m_pi'].mean,100*fit.p['m_pi'].sdev),   'm_q' : '0.01(1.0)' ,
                        'zwp'  : gv.gvar(fit.p['zwp'].mean,100*fit.p['zwp'].sdev)  ,   'f_pi': '0.05(10.0)'})
                        # 'za':    za                                                ,   'zp'  :  zp })
    print("ini_val2=",ini_val2)
    fit = lsqfit.nonlinear_fit(
        data  = (tsep_dctnry , date_3func),         #data to be fitted
        fcn   = fit_joint_function,                             #funcion to be fitted
        prior = ini_val2,                            #initial value with error
        # p0 = ini_val2,                               #initial value without error
        debug = True,
        svdcut= 1e-8
    )
    print( fit.format(True) )
    
    return fit


##-------------------------------------------------------------------------------------------------------------------------------------
##-------------------------------------------------------------------------------------------------------------------------------------
def joint_fit_2E(tpc_PP_wp,tpc_PP_ww,tpc_AP_wp,
                 time_strt, time_end, start,end,
                 c0,E0,c1,E1,
                 z_p,z_a):
    import numpy as np
    import gvar as gv
    print("excuting: fit2pt_jack.py")
    def ft_mdls_2E(t_dctnry, p):     ##fitting function to be fitted
        mdls = {}
        t   = t_dctnry['c2pt']
        mdls['c2wp'] = (p['zwp']/p['m_pi']) * np.exp(-p['m_pi']*timehalf) * np.cosh(p['m_pi']*(t-timehalf))\
                    +p['c1']*np.exp(-p['E1']*timehalf)*np.cosh(p['E1']*(t-timehalf))
        return mdls

    def fit_joint_function_2E(t_dctnry, p):
        func = {'joint':[]}
        for t in t_dctnry['c2pt']:
            if (t<time):
                func['joint'].append(
                    (p['zwp']/p['m_pi']) * np.exp(-timehalf * p['m_pi']) * np.cosh(p['m_pi']*(t-timehalf)) \
                    + p['c1'] * np.exp(-p['E1']*timehalf) * np.cosh(p['E1']*(t-timehalf))
                    )
            elif((t<2*time)):
                func['joint'].append(
                    4*(zp/za) * (np.sinh(p['m_pi'])/p['m_pi']) * p['m_q'] + p['b1']*np.exp(-(t-time)*(p['E1']-p['m_pi']))
                    )
            else:
                func['joint'].append(
                    p['f_pi']*(p['m_pi']**2)/( 2*zp*p['m_q']*p['zwp']**(1/2) ) + p['b2']*np.exp(-(t-2*time)*(p['E1']-p['m_pi']))
                    )
        return func


# data
    print("joint_fit_2E: I am read the joint data")
    ax_confg=0
    ax_time=1
    numb_conf = tpc_PP_wp.jack_cfunc_re.shape[ax_confg]       #number of configuration.
    time = tpc_PP_wp.jack_cfunc_re.shape[ax_time]                             #the size of time slice
    timehalf = time//2
    t_ary = np.array(range(0,time))
    # time_strt=9
    # time_end=27
    tsep_dctnry = {'c2pt': t_ary[time_strt:time_end]}
    za = z_a.mean
    zp = z_p.mean

    d_AP_jack = np.array([[404.404]*time]*numb_conf)
    d_AP_ave = np.array([404.404]*time)
    for t in range(1,time-1):
        for cfg in range(numb_conf):
            d_AP_jack[cfg,t] = (tpc_AP_wp.jack_cfunc_re[cfg,t-1]-tpc_AP_wp.jack_cfunc_re[cfg,t+1])/tpc_PP_wp.jack_cfunc_re[cfg,t]
        d_AP_ave[t] = np.mean(d_AP_jack[:,t])
    cov_d_AP = ( (numb_conf-1) * np.cov( np.transpose(d_AP_jack,axes=(1,0)) ) ) 

    ratio_pw_jack = np.array([[404.404]*time]*numb_conf)
    ratio_pw_ave = np.array([404.404]*time)
    for t in range(1,time):
        for cfg in range(numb_conf):
            ratio_pw_jack[cfg,t] = (tpc_PP_wp.jack_cfunc_re[cfg,t]/tpc_PP_ww.jack_cfunc_re[cfg,t])**(1/2)
        ratio_pw_ave[t] = np.mean(ratio_pw_jack[:,t])
    cov_ratio_pw = ( (numb_conf-1) * np.cov(np.transpose(ratio_pw_jack,axes=(1,0))) ) 

    pp_wp_jack = np.array([[404.404]*time]*numb_conf)
    pp_wp_ave  = np.array([404.404]*time)
    for t in range(1,time):
        for cfg in range(numb_conf):
            pp_wp_jack[cfg,t] = tpc_PP_wp.jack_cfunc_re[cfg,t]
        pp_wp_ave[t] = np.mean(pp_wp_jack[:,t])
    cov_pp_wp = ( (numb_conf-1) * np.cov(np.transpose(pp_wp_jack,axes=(1,0))) ) 


    joint_data     = np.array([[404.404]*(3*time)]*numb_conf)
    joint_data_ave = np.array([404.404]*(3*time))
    for t in range(time):
        joint_data[:,t]   = pp_wp_jack[:,t]
        joint_data_ave[t] = np.mean( joint_data[:,t],axis=0 )

        joint_data[:,t+time]          = d_AP_jack[:,t]
        joint_data_ave[t+time]        = np.mean( joint_data[:,t+time],axis=0 )

        joint_data[:,t+2*time]     = ratio_pw_jack[:,t]
        joint_data_ave[t+2*time]   = np.mean( joint_data[:,t+2*time],axis=0 )


#fitting function to be fitted
    cov_joint_data = ( (numb_conf-1) * np.cov(np.transpose(joint_data,axes=(1,0))) )


    print("joint_fit_2E: I am fitting the pion energy")
    date_tpc = {'c2wp':  gv.gvar(pp_wp_ave[time_strt : time_end], cov_pp_wp[time_strt:time_end,time_strt:time_end])}
    ini_val1 = gv.gvar({'m_pi':gv.gvar(E0.mean,10*E0.sdev),
                        'zwp':gv.gvar((c0*E0).mean, 10*(c0*E0).sdev),
                        'c1': gv.gvar(c1.mean, 10*c1.sdev),
                        'E1': gv.gvar(E1.mean, 10*E1.sdev)})
    fit = lsqfit.nonlinear_fit(
                                data  = (tsep_dctnry , date_tpc),         #data to be fitted
                                fcn   = ft_mdls_2E,                             #funcion to be fitted
                                prior = ini_val1,
                                # p0    = ini_val2,                               #initial value without error
                                debug = True
                                )

    print("joint_fit_2E: I am joint fitting")
    m_pi=fit.p['m_pi']
    zwp=fit.p['zwp']
    c1=fit.p['c1']
    E1=fit.p['E1']
    ini_val2=gv.gvar({  'm_pi':gv.gvar(m_pi.mean,m_pi.sdev),
                        'zwp':gv.gvar(zwp.mean,  zwp.sdev),
                        'c1':gv.gvar(c1.mean,  c1.sdev),
                        'E1':gv.gvar(E1.mean,  E1.sdev),
                        'm_q':'0.1(1.0)',
                        'f_pi':'1.0(10.0)',
                        'b1':'1(1000)',
                        'b2':'1(1000)'})
    t_ary = np.array(range(3*time))
    min_chi2=100000
    win=[]
    min_interval=10
    time_strt=start
    time_end=end
    r_chi_2E=1.3
    for win_start in range(time_strt,time_end-min_interval):
        for win_end in range(time_strt+min_interval,time_end):
            if (win_end-win_start>=min_interval):

                tsep_dctnry = {'c2pt': np.hstack((t_ary[win_start:win_end], t_ary[(win_start+time):(win_end+time)], t_ary[(win_start+2*time):(win_end+2*time)]))}
                date_3func = {
                  'joint': gv.gvar( 
                              np.hstack((joint_data_ave[win_start : win_end],
                                        joint_data_ave[(win_start+time):(win_end+time)],
                                        joint_data_ave[(win_start+2*time):(win_end+2*time)])),
                              np.vstack(( np.hstack((cov_joint_data[win_start:win_end, win_start:win_end],                    cov_joint_data[win_start:win_end, (win_start+time):(win_end+time)],                   cov_joint_data[win_start:win_end,(win_start+2*time):(win_end+2*time)] )),
                                          np.hstack((cov_joint_data[(win_start+time):(win_end+time), win_start:win_end],      cov_joint_data[(win_start+time):(win_end+time), (win_start+time):(win_end+time)],     cov_joint_data[(win_start+time):(win_end+time),(win_start+2*time):(win_end+2*time)] )),
                                          np.hstack((cov_joint_data[(win_start+2*time):(win_end+2*time), win_start:win_end],  cov_joint_data[(win_start+2*time):(win_end+2*time), (win_start+time):(win_end+time)], cov_joint_data[(win_start+2*time):(win_end+2*time),(win_start+2*time):(win_end+2*time)] ))
                                        )) 

                              )
                }

                # try:
                fit = lsqfit.nonlinear_fit(
                    data  = (tsep_dctnry , date_3func),             #data to be fitted
                    fcn   = fit_joint_function_2E,                             #funcion to be fitted
                    prior = ini_val2,                            #initial value with error
                    # p0 = ini_val2,                               #initial value without error
                    debug = True
                )
                

                print(win_start,win_end,f"fit.chi2={fit.chi2/fit.dof},c1={fit.p}")
            
                if ( (fit.chi2 / fit.dof)<r_chi_2E):   
                    if(  (win_end - win_start)>(end - start) 
                        ):
                        min_chi2= fit.chi2/fit.dof
                        start = win_start
                        end = win_end
                        fitresult=fit
                elif ( (fit.chi2 / fit.dof)<min_chi2 ):
                    min_chi2= fit.chi2/fit.dof
                    start = win_start
                    end = win_end
                    fitresult=fit
                # except Exception:
                #     print(win_start,win_end," is bad, ignore")

    print(f"min_chi2_win_2E: second fit:min_chi2={min_chi2},start={start},end={end}:")
    print(fitresult.format(True))

    return fitresult,start,end

##-------------------------------------------------------------------------------------------------------------------------------------
##-------------------------------------------------------------------------------------------------------------------------------------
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

    loc_task = MPI_task_distribution(num_task=(task['order'][-1]+1),size=mpisize)
    def solve_fit():
        array_chi2=[]
        for i in loc_task[rank]:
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






##-------------------------------------------------------------------------------------------------------------------------------------
##-------------------------------------------------------------------------------------------------------------------------------------
def joint_fit_jack_pall(comm,tpc_PP_wp,tpc_PP_ww,tpc_AP_wp,
                          time_strt, time_end,fit_correlation,
                          z_p,z_a,rq_chi2):

    func_name = "joint_fit_jack_pall"
    rank = comm.Get_rank()
    mpisize = comm.Get_size()

    tpc_PP_wp = comm.bcast(tpc_PP_wp,root=0)
    tpc_PP_ww = comm.bcast(tpc_PP_ww,root=0)
    tpc_AP_wp = comm.bcast(tpc_AP_wp,root=0)

    resample_type = tpc_PP_wp.resample_type
    
    if (rank == 0):
        print(f"excuting:{func_name}")
##defining the fitting function
    def ft_mdls_1E(t_dctnry, p):     
        mdls = {}
        t   = t_dctnry['c2pt']
        mdls['c2pt'] = (p['zwp']/p['m_pi']) * np.exp(-p['m_pi']*timehalf) * np.cosh(p['m_pi']*(t-timehalf))
        return mdls

    def fit_joint_function(t_dctnry, p):
        lent = len(t_dctnry['c2pt'])
        func = {'joint': [0.0]*(lent) }

        ii=0
        for t in t_dctnry['c2pt']:
            if (t<time):
                func['joint'][ii] = ( p['zwp']/p['m_pi'] * np.exp(-timehalf * p['m_pi']) * np.cosh(p['m_pi']*(t-timehalf)) )
            elif((t<2*time)):
                func['joint'][ii] = (4*(zp/za) * (np.sinh(p['m_pi'])/p['m_pi']) * p['m_q'])         #quark mass
            else:
                func['joint'][ii] = (p['f_pi']*(p['m_pi']**2)/( 2*zp*p['m_q']*p['zwp']**(1/2) ))
            ii=ii+1
        return func
### non-correlating function
    # def fit_joint_function(t_dctnry, p):
    #     func = {}
    #     # for t in t_dctnry['c2pt']:
    #     t = t_dctnry['c2pt']
    #     func['c2wp'] = (p['zwp']/p['m_pi'] *np.exp(-timehalf * p['m_pi']) * np.cosh(p['m_pi']*((t-timehalf))))
    #     func['A4P']  = (4*(zp/za) * (np.sinh(p['m_pi'])/p['m_pi']) * p['m_q'] + 0*t)
    #     func['ratio']= (p['f_pi']*(p['m_pi']**2)/( 2*zp*p['m_q']*p['zwp']**(1/2) ) + 0*t)
    #     return func

    time = 0
    za = z_a.mean
    zp = z_p.mean
    if (resample_type =='Jackknife'):
        numb_conf     = tpc_PP_wp.jack_cfunc_re.shape[0]
        err_factor    = np.sqrt(numb_conf-1)
        r_cfunc_PP_wp = tpc_PP_wp.jack_cfunc_re
        r_cfunc_PP_ww = tpc_PP_ww.jack_cfunc_re
        r_cfunc_AP_wp = tpc_AP_wp.jack_cfunc_re
    elif (resample_type =='Bootstrap'):
        numb_conf     = tpc_PP_wp.btstrp_cfunc_re.shape[0]
        err_factor    = np.sqrt(numb_conf/(numb_conf-1))
        r_cfunc_PP_wp = tpc_PP_wp.btstrp_cfunc_re
        r_cfunc_PP_ww = tpc_PP_ww.btstrp_cfunc_re
        r_cfunc_AP_wp = tpc_AP_wp.btstrp_cfunc_re
    else:
        print(f"{func_name}: I don't know what's the resample style {resample_type}")
        exit()

    if (rank==0):
        print(f"{func_name}:I am read the joint data;")
        # numb_conf = tpc_PP_wp.jack_cfunc_re.shape[0]                          #number of configuration.
    time = r_cfunc_PP_wp.shape[1]                                               #the size of time slice
    t_arr = np.array(range(time))
    timehalf = time//2


###creating the joint data
    joint_data = {}
    joint_data = creat_joint_data(
        fit_correlation,r_cfunc_PP_wp,r_cfunc_AP_wp,r_cfunc_PP_ww,err_factor
                                    )
    ini_val1 = { 'm_pi':0.135,'zwp':10 }
    def assemble_fit_data_func(t,data,cov_data,t0,tf):
        t_arr = {'c2pt': t[t0:tf]}
        if (fit_correlation):
            fit_data_arr = {'c2pt': gv.gvar(data[t0:tf], cov_data[t0:tf, t0:tf])}
        else:
            fit_data_arr = {'c2pt': gv.gvar(data[t0:tf], cov_data[t0:tf])}
        return t_arr,fit_data_arr

    [t0_ave,tf_ave] = proper_chi2_win4twopt_fit_pall( 
                            comm,
                            joint_data['mean'],joint_data['cov'],
                            time_strt, time_end,
                            ft_mdls_1E, assemble_fit_data_func,
                            r_chi=1.2, ini_val=ini_val1      )
    # print(t_arr)
    tsep_dctnry,date_tpc = assemble_fit_data_func(
                                t_arr,joint_data['mean'],joint_data['cov'],t0_ave,tf_ave
                                                    )
    if (rank==0):                                      
        print(f"{func_name}: previous non-joint fit")
    fit_ave = lsqfit.nonlinear_fit(
            data  = (tsep_dctnry, date_tpc),         #data to be fitted
            fcn   = ft_mdls_1E,                             #funcion to be fitted
            # prior = ini_val1,
            p0 = ini_val1,
            debug = True,
            svdcut= 1e-8
                                    )
##
    if (rank==0):
        print(f"{func_name}:fit_ave.p:",fit_ave.format(True))
        print("fit_ave.p:",fit_ave.p)
    # if rank==0:
        # ini_val2=gv.gvar( 
        #             {'m_pi': gv.gvar(fit_ave.p['m_pi'].mean,100*fit_ave.p['m_pi'].sdev),   'm_q' : '0.1(1.0)' ,
        #             'zwp'  : gv.gvar(fit_ave.p['zwp'].mean,100*fit_ave.p['zwp'].sdev)  ,   'f_pi': '0.2(10.0)'}
        #                     )
    ini_val2={'m_pi': fit_ave.p['m_pi'].mean,   'm_q' : 0.1 ,
              'zwp' : fit_ave.p['zwp'].mean,    'f_pi': 0.2}
                
### use average data to get the most proper windows.
    t_ary = np.array(range(3*time))
    min_interval = 10
    task = {'order':[], 'win':[]}
    i=0
    if (rank==0):
        for win_start in range(time_strt,time_end-min_interval):
            for win_end in range(time_strt+min_interval,time_end):
                if ( win_end-win_start>=min_interval ):
                    task['order'].append(i)
                    task['win'].append(np.array([win_start,win_end]))
                    i=i+1
    task = comm.bcast(task, root=0)
    loc_task = MPI_task_distribution(num_task=len(task['order']),size=mpisize)

##function be use to calculate chi2 from different windows.
    def min_chi2_joint_fit():
        array_chi2 = [0.0]*len(loc_task[rank])
        print(len(loc_task[rank]))
        array_p1   = [{}]*len(loc_task[rank])
        ii=0
        for i in loc_task[rank]:
            win_start = task['win'][i][0]
            win_end   = task['win'][i][1]
            tsep_dctnry,date_3func_ave = \
                assemble_fit_data_joint_func(t_ary,joint_data['mean'],joint_data['cov'],
                                             win_start,win_end,time,fit_correlation)
            try:
                fit = lsqfit.nonlinear_fit(
                        data  = (tsep_dctnry , date_3func_ave),         #data to be fitted
                        fcn   = fit_joint_function,                             #funcion to be fitted
                        # prior = ini_val2,
                        p0    = ini_val2,                               #initial value without error
                        debug = True
                        )
                array_chi2[ii]= fit.chi2/fit.dof
                array_p1[ii]  = fit.p
            except Exception:
                print("position1: task:",task['order'][i],'----',"fit badly")
                array_chi2[ii] = (-99.9)
                array_p1[ii]   = {}
            ii = ii+1
        return array_chi2,array_p1
    array_chi2,array_p1 = min_chi2_joint_fit()

    if (rank==0):
        for process in range(1, mpisize):
            array_chi2 = array_chi2 + comm.recv(source=process, tag=345456)
            array_p1   = array_p1   + comm.recv(source=process, tag=235482)
        # print(array_chi2)
    else:
        comm.send( array_chi2, dest=0, tag=345456 )
        comm.send( array_p1, dest=0, tag=235482 )

## comparing the chi2 and length of window to find the most proper window.
    win = []
    # p1  = {}
    if (rank==0):
        r_chi = float(rq_chi2)
        print(f"required chi2: {r_chi}")
        min_chi2 = array_chi2[0]
        win = task['win'][0]
        # p1  = array_p1[0]
        
        for i in range(1,len(task['order'])):
            # print('array_chi2[i]=',array_chi2[i])
            if array_chi2[i]<0:
                continue
            else:
                if ( array_chi2[i] < r_chi ):   
                    if( (min_chi2>r_chi)  or\
                        (min_chi2<r_chi)  and (task['win'][i][1] -task['win'][i][0] ) > (win[1] -win[0]) ):
                        min_chi2 = array_chi2[i]
                        win      = task['win'][i]

                elif ( array_chi2[i]<min_chi2 ):
                    min_chi2 = array_chi2[i]
                    win      = task['win'][i]
        if min_chi2 ==(-99.9):
            print(f"{func_name}: something is wrong, the min_chi2 is 'none',please check")
            exit()

        print("min_chi2_win_pall:"," min_chi2==",min_chi2,"; windows==",win)
    win = comm.bcast(win,root=0)
    

    if (rank==0):
        print("joint_fit_jack_pall: the new window for joint fitting be:", win,"and the fit table of average data as following")
    time_strt = win[0]
    time_end  = win[1]
    tsep_dctnry,date_3func_ave =\
        assemble_fit_data_joint_func(t_ary,joint_data['mean'],joint_data['cov'],time_strt,time_end,time,fit_correlation)
    fit_ave = lsqfit.nonlinear_fit(
                data  = (tsep_dctnry , date_3func_ave),         #data to be fitted
                fcn   = fit_joint_function,                             #funcion to be fitted
                # prior = ini_val2,                            #initial value with error
                p0 = ini_val2,                               #initial value without error
                debug = True,
                svdcut= 1e-8
                                        )
    if (rank==0):
        print( fit_ave.format(True) )
    loc_task  = MPI_task_distribution(num_task=joint_data['sample'].shape[0],size=mpisize)
    def excute_jack_fit():
        for i in loc_task[rank]:
            tsep_dctnry,date_3func = \
                assemble_fit_data_joint_func(
                    t_ary,joint_data['sample'][i,:],joint_data['cov'],
                    time_strt,time_end,time,fit_correlation
            )
            fit = lsqfit.nonlinear_fit(
                data  = (tsep_dctnry , date_3func),         #data to be fitted
                fcn   = fit_joint_function,                             #funcion to be fitted
                # prior = ini_val2,                            #initial value with error
                p0 = ini_val2,                               #initial value without error
                debug = True,
                svdcut= 1e-8
            )
            para=fit.p
            # print(para)
            para['chi2'] = fit.chi2/fit.dof
            fit_result.append(para)

    if rank==0:
        ti = timer()
    fit_result = []
    excute_jack_fit()
    if (rank==0):
        for process in range(1, mpisize):
            if (loc_task[process]!='none'):
                fit_result = fit_result + comm.recv(source=process, tag=245123562)
    else:
        if (loc_task[rank]!='none'):
            comm.send( fit_result, dest=0, tag=245123562 )
    if rank==0:
        tf = timer()
        print(f"{func_name}: samples jit use the time {tf-ti} secs.")
    if (rank==0):
        arr_m_pi = np.array([fit_result[i]['m_pi'].mean for i in range(len(fit_result))])
        m_pi = gv.gvar(fit_ave.p['m_pi'].mean,err_factor*np.std(arr_m_pi))

        arr_m_q = np.array([fit_result[i]['m_q'].mean for i in range(len(fit_result))])
        m_q = gv.gvar(fit_ave.p['m_q'].mean,err_factor*np.std(arr_m_q))

        arr_zwp = np.array([fit_result[i]['zwp'].mean for i in range(len(fit_result))])
        zwp = gv.gvar(fit_ave.p['zwp'].mean,err_factor*np.std(arr_zwp))

        arr_f_pi = np.array([fit_result[i]['f_pi'].mean for i in range(len(fit_result))])
        f_pi = gv.gvar(fit_ave.p['f_pi'].mean,err_factor*np.std(arr_f_pi))

        arr_chi2 = np.array([fit_result[i]['chi2'] for i in range(len(fit_result))])
        # chi2 = gv.gvar(np.mean(arr_chi2),np.std(arr_chi2))
        chi2 = fit_ave.chi2/fit_ave.dof

##effective mass 
        tl = np.linspace(start=(time_strt),stop=(time_end-1),num=10*(time_end-time_strt))
        # print("func--x:",tl)
        # print("check:",tl.shape,arr_m_pi.shape)
        # exit()
        func2pt = np.array([[0.0]*tl.shape[0]]*arr_m_pi.shape[0])
        for i in range(len(arr_m_pi)):
            para = {'m_pi': arr_m_pi[i],'m_q':arr_m_q[i],'zwp':arr_zwp[i],'f_pi':arr_f_pi[i]}
            func2pt[i,:] = fit_ave.fcn({'c2pt':tl},para)['joint']
##result
        result = {
            'p0':{'m_pi':m_pi,'m_q':m_q,'zwp':zwp,'f_pi':f_pi},
            'chi2':chi2,
            'fit_ave':fit_ave,
            'windows':[time_strt,time_end],
            'func2pt':func2pt,
            'functl':tl
                    }
        print(result['p0'])
    # exit()

    comm.Barrier()
    if (rank==0):
        return result
    else:
        return {}

##-------------------------------------------------------------------------------------------------------------------------------------
##-------------------------------------------------------------------------------------------------------------------------------------
def joint_fit_jack_fixwindows_pall(comm,
                                    tpc_PP_wp,tpc_PP_ww,tpc_AP_wp,
                                    fix_time_strt,fix_time_end,fit_correlation,
                                    z_p,z_a):
    import sys
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    tpc_PP_wp = comm.bcast(tpc_PP_wp,root=0)
    tpc_PP_ww = comm.bcast(tpc_PP_ww,root=0)
    tpc_AP_wp = comm.bcast(tpc_AP_wp,root=0)
    if rank == 0:
        print("size of data:",sys.getsizeof(tpc_PP_wp))
    resample_type = tpc_PP_wp.resample_type
    func_name = "joint_fit_jack_fixwindows_pall"

    if (rank == 0):
        print(f"excuting:{func_name}")

    def fit_joint_function(t_dctnry, p):
        lent = len(t_dctnry['c2pt'])
        func = {'joint':[0.0]*lent}
        i = 0
        for t in t_dctnry['c2pt']:
            if (t<time):
                func['joint'][i] = ( p['zwp']/p['m_pi'] * np.exp(-timehalf * p['m_pi']) * np.cosh(p['m_pi']*(t-timehalf)) )
            elif((t<2*time)):
                func['joint'][i] = (4*(zp/za) * (np.sinh(p['m_pi'])/p['m_pi']) * p['m_q'])         #quark mass
            else:
                func['joint'][i] = (p['f_pi']*(p['m_pi']**2)/( 2*zp*p['m_q']*p['zwp']**(1/2) ))
            i=i+1
        return func
  
    if (resample_type =='Jackknife'):
        numb_conf     = tpc_PP_wp.jack_cfunc_re.shape[0]
        err_factor    = np.sqrt(numb_conf-1)
        r_cfunc_PP_wp = tpc_PP_wp.jack_cfunc_re
        r_cfunc_PP_ww = tpc_PP_ww.jack_cfunc_re
        r_cfunc_AP_wp = tpc_AP_wp.jack_cfunc_re
    elif (resample_type =='Bootstrap'):
        numb_conf     = tpc_PP_wp.btstrp_cfunc_re.shape[0]
        err_factor    = np.sqrt(numb_conf/(numb_conf-1))
        r_cfunc_PP_wp = tpc_PP_wp.btstrp_cfunc_re
        r_cfunc_PP_ww = tpc_PP_ww.btstrp_cfunc_re
        r_cfunc_AP_wp = tpc_AP_wp.btstrp_cfunc_re
    else:
        print(f"meff_arcch_sample_pall: I don't know what's the resample style {resample_type}")
        exit()

    za = z_a.mean
    zp = z_p.mean
    time = r_cfunc_PP_wp.shape[1]
    t_ary = np.array(range(3*time))
    time = r_cfunc_PP_wp.shape[1]                             #the size of time slice
    timehalf = time//2
    joint_data = {}
    joint_data = creat_joint_data(
        fit_correlation,r_cfunc_PP_wp,r_cfunc_AP_wp,r_cfunc_PP_ww,err_factor
                                    )
##-------------------------------------------------------------------------------------------------------------------------------------
    if (rank==0):
        print(f"{func_name}:1.first step, use the average without correlation and priorly fit to get initail values:")
    ini_val1 = { 'm_pi':0.1,'zwp':10,'f_pi':0.010,'m_q':0.01 }
    temp_joint_data = creat_joint_data(0,r_cfunc_PP_wp,r_cfunc_AP_wp,r_cfunc_PP_ww,err_factor)
    tsep_dctnry,date_3func_ave = \
        assemble_fit_data_joint_func(t_ary,temp_joint_data['mean'],temp_joint_data['cov'],fix_time_strt,fix_time_end,time,fit_correlation=0)
    fit_pior = lsqfit.nonlinear_fit(
                data  = (tsep_dctnry , date_3func_ave),                 #data to be fitted
                fcn   = fit_joint_function,                             #funcion to be fitted
                # prior = ini_val2,                                     #initial value with error
                p0 = ini_val1,                                          #initial value without error
                debug = True,
                svdcut= 1e-8
    )
    if (rank==0):
        print( "the prior result:\n",fit_pior.format(True) )

    if (rank==0):
        print(f"{func_name}:2.second step, use the average with correlation to get the mean of m_pi and m_q:")

    # ini_val2 = { 'm_pi':gv.gvar(fit_pior.p['m_pi'].mean, 5*fit_pior.p['m_pi'].sdev),
    #               'zwp':gv.gvar(fit_pior.p['zwp'].mean,  5*fit_pior.p['zwp'].sdev),
    #              'f_pi':gv.gvar(fit_pior.p['f_pi'].mean, 5*fit_pior.p['f_pi'].sdev),
    #               'm_q':gv.gvar(fit_pior.p['m_q'].mean,  5*fit_pior.p['m_q'].sdev )
    # }
    ini_val2 = { 'm_pi':fit_pior.p['m_pi'].mean,
                  'zwp':fit_pior.p['zwp'].mean, 
                 'f_pi':fit_pior.p['f_pi'].mean,
                  'm_q':fit_pior.p['m_q'].mean,
    }
    del fit_pior
    gc.collect()
    tsep_dctnry,date_3func_ave = \
        assemble_fit_data_joint_func(t_ary,joint_data['mean'],joint_data['cov'],fix_time_strt,fix_time_end,time,fit_correlation)
    fit_ave = lsqfit.nonlinear_fit(
                data  = (tsep_dctnry , date_3func_ave),         #data to be fitted
                fcn   = fit_joint_function,                             #funcion to be fitted
                # prior = ini_val2,                                   #initial value with error
                p0 = ini_val2,                                    #initial value without error
                debug = True,
                svdcut= 1e-8
                                    )
    if rank==0:                                    
        print(fit_ave.format(True))
    loc_task  = MPI_task_distribution(num_task=joint_data['sample'].shape[0],size=mpisize,mpi_rank=rank)
    if rank==0:
        print("huzhch,dimension:",joint_data['sample'].shape[0])
    fit_result= [{}]*len(loc_task)
    def excute_jack_fit():
        ii=0
        ttt = 0.0
        for i in loc_task:
            tsep_dctnry,date_3func = \
                assemble_fit_data_joint_func(t_ary,joint_data['sample'][i,:],joint_data['cov'],\
                                             fix_time_strt,fix_time_end,time,fit_correlation)
            t00 = timer()
            fit = lsqfit.nonlinear_fit(
                data  = (tsep_dctnry , date_3func),         #data to be fitted
                fcn   = fit_joint_function,                             #funcion to be fitted
                # prior = ini_val2,                            #initial value with error
                p0    = ini_val2,                               #initial value without error
                debug = True,
                svdcut= 1e-8
            )
            tff = timer()
            ttt = ttt - (t00-tff)
            # if rank==0:
            #     if i==loc_task[rank][-1]:
            para=fit.p
            para['chi2']  = fit.chi2/fit.dof
            fit_result[ii] = para
            ii=ii+1
        del fit
        gc.collect()
        if rank==0:
            print("huzc--fit time:",ttt)
        return 0

    if rank==0:
        ti = timer()
    excute_jack_fit()

    if rank==0:
        tf = timer()
        print(f"{func_name}:excute_jack_fit used the time {tf-ti} secs.")

    # if rank==0:
    #     ti = timer()
    
    # for i in range(10000):
    #     for j in range(10000):
    #         k = i+j

    # if rank==0:
    #     tf = timer()
    #     print(f"{func_name}:test function used the time {tf-ti} secs.")

    if rank==0:
        ti = timer()
    if (rank==0):
        for process in range(1, mpisize):
            if (loc_task!='none'):
                fit_result = fit_result + comm.recv(source=process, tag=245)
    else:
        if (loc_task!='none'):
            comm.send( fit_result, dest=0, tag=245 )
    if rank==0:
        tf = timer()
        print(f"{func_name}: exchange data used the time {tf-ti} secs.")
    if (rank==0):
        ti = timer()
        arr_m_pi = np.array([fit_result[i]['m_pi'].mean for i in range(len(fit_result))])
        m_pi = gv.gvar(fit_ave.p['m_pi'].mean,err_factor*np.std(arr_m_pi))

        arr_m_q = np.array([fit_result[i]['m_q'].mean for i in range(len(fit_result))])
        m_q = gv.gvar(fit_ave.p['m_q'].mean,err_factor*np.std(arr_m_q))

        arr_zwp = np.array([fit_result[i]['zwp'].mean for i in range(len(fit_result))])
        zwp = gv.gvar(fit_ave.p['zwp'].mean,err_factor*np.std(arr_zwp))

        arr_f_pi = np.array([fit_result[i]['f_pi'].mean for i in range(len(fit_result))])
        f_pi = gv.gvar(fit_ave.p['f_pi'].mean,err_factor*np.std(arr_f_pi))

        arr_chi2 = np.array([fit_result[i]['chi2'] for i in range(len(fit_result))])
        # chi2 = gv.gvar(np.mean(arr_chi2),np.std(arr_chi2))
        chi2 = fit_ave.chi2/fit_ave.dof

        chi_data = object.Chipt_mq_data()
        chi_data.initail(arr_m_pi,arr_m_q,arr_f_pi,arr_zwp)

        tf = timer()
        print(f"{func_name}: collect data use the time {tf-ti} secs.")
##effective mass 
        tl = np.linspace(start=(fix_time_strt),stop=(fix_time_end-1),num=10*(fix_time_end-fix_time_strt))
        print("func--x:",tl)
        func2pt = np.array([[0.0]*tl.shape[0]]*len(arr_m_pi))
        for i in range(len(arr_m_pi)):
            para = {'m_pi': arr_m_pi[i],'m_q':arr_m_q[i],'zwp':arr_zwp[i],'f_pi':arr_f_pi[i]}
            func2pt[i,:] = fit_ave.fcn({'c2pt':tl},para)['joint']
        del fit_ave.fcn
        gc.collect()

##result
        result = {
            'p0':{'m_pi':m_pi,'m_q':m_q,'zwp':zwp,'f_pi':f_pi},
            'chi2':chi2,
            # 'fit_ave':fit_ave,
            'windows':[fix_time_strt,fix_time_end],
            'func2pt':func2pt,
            'functl':tl
                    }
        print(result['p0'])
    # exit()

    comm.Barrier()
    if (rank==0):
        return result,chi_data
    else:
        return {},[]



##-------------------------------------------------------------------------------------------------------------------------------------
##-------------------------------------------------------------------------------------------------------------------------------------
def joint_fit_jack_2E_pall(
        comm, 
        tpc_PP_wp,         tpc_PP_ww,       tpc_AP_wp,
        fit_windows_start, fit_windows_end,
        z_p,               z_a,             rq_chi2):
    func_name="joint_fit_jack_2E_pall:"
    rank    = comm.Get_rank()
    mpisize = comm.Get_size()
    tpc_PP_wp = comm.bcast(tpc_PP_wp,root=0)
    tpc_PP_ww = comm.bcast(tpc_PP_ww,root=0)
    tpc_AP_wp = comm.bcast(tpc_AP_wp,root=0)

    resample_type = tpc_PP_wp.resample_type
    if (rank ==0):                  
        print(f"{func_name}")


    def ft_mdls_1E(t_dctnry, p):     
        mdls = {}
        t   = t_dctnry['c2pt']
        mdls['c2pt'] = (p['zwp']/p['m_pi']) * np.exp(-p['m_pi']*timehalf) * np.cosh(p['m_pi']*(t-timehalf))
        return mdls

    def ft_mdls_2E(t_dctnry, p):     ##fitting function to be fitted
        mdls = {}
        t   = t_dctnry['c2pt']
        mdls['c2pt'] = (p['zwp']/p['m_pi']) * np.exp(-p['m_pi']*timehalf) * np.cosh(p['m_pi']*(t-timehalf))\
                    +p['c1']*np.exp(-p['E1']*timehalf)*np.cosh(p['E1']*(t-timehalf))
        return mdls

    def fit_joint_function_2E(t_dctnry, p):
        func = {'joint':[]}
        for t in t_dctnry['c2pt']:
            if (t<time):
                func['joint'].append(
                    (p['zwp']/p['m_pi']) * np.exp(-timehalf * p['m_pi']) * np.cosh(p['m_pi']*(t-timehalf)) \
                    + p['c1'] * np.exp(-timehalf*p['E1']) * np.cosh(p['E1']*(t-timehalf))
                    )
            elif((t<2*time)):
                func['joint'].append(
                    4*(zp/za) * (np.sinh(p['m_pi'])/p['m_pi']) * p['m_q'] + p['b1']*np.exp(-(t-time)*(p['E1']-p['m_pi']))
                    )
            else:
                func['joint'].append(
                    p['f_pi']*(p['m_pi']**2)/( 2*zp*p['m_q']*p['zwp']**(1/2) ) + p['b2']*np.exp(-(t-2*time)*(p['E1']-p['m_pi']))
                    )
        return func

    time = 0
    za = z_a.mean
    zp = z_p.mean
    if (resample_type =='Jackknife'):
        numb_conf     = tpc_PP_wp.jack_cfunc_re.shape[0]
        err_factor    = np.sqrt(numb_conf-1)
        r_cfunc_PP_wp = tpc_PP_wp.jack_cfunc_re
        r_cfunc_PP_ww = tpc_PP_ww.jack_cfunc_re
        r_cfunc_AP_wp = tpc_AP_wp.jack_cfunc_re
    elif (resample_type =='Bootstrap'):
        numb_conf     = tpc_PP_wp.btstrp_cfunc_re.shape[0]
        err_factor    = np.sqrt(numb_conf/(numb_conf-1))
        r_cfunc_PP_wp = tpc_PP_wp.btstrp_cfunc_re
        r_cfunc_PP_ww = tpc_PP_ww.btstrp_cfunc_re
        r_cfunc_AP_wp = tpc_AP_wp.btstrp_cfunc_re
    else:
        print(f"{func_name}I don't know what's the resample style {resample_type}")
        exit()

    time = r_cfunc_PP_wp.shape[1]                             #the size of time slice
    t_arr = np.array(range(time))
    timehalf = time//2
    za = z_a.mean
    zp = z_p.mean

    if (resample_type =='Jackknife'):
        numb_conf     = tpc_PP_wp.jack_cfunc_re.shape[0]
        err_factor    = np.sqrt(numb_conf-1)
        r_cfunc_PP_wp = tpc_PP_wp.jack_cfunc_re
        r_cfunc_PP_ww = tpc_PP_ww.jack_cfunc_re
        r_cfunc_AP_wp = tpc_AP_wp.jack_cfunc_re
    elif (resample_type =='Bootstrap'):
        numb_conf     = tpc_PP_wp.btstrp_cfunc_re.shape[0]
        err_factor    = np.sqrt(numb_conf/(numb_conf-1))
        r_cfunc_PP_wp = tpc_PP_wp.btstrp_cfunc_re
        r_cfunc_PP_ww = tpc_PP_ww.btstrp_cfunc_re
        r_cfunc_AP_wp = tpc_AP_wp.btstrp_cfunc_re
    else:
        print(f"{func_name}: I don't know what's the resample style {resample_type}")
        exit()
    fit_correlation=1
    joint_data = {}
    joint_data = creat_joint_data(
        fit_correlation,r_cfunc_PP_wp,r_cfunc_AP_wp,r_cfunc_PP_ww,err_factor
                                    )

    if (rank==0):
        print(f"{func_name}first step, find the proper windows for one state energy fitting.")
    comm.Barrier()


    def assemble_non_joint_func(t,data,cov_data,t0,tf):
        t_arr = {'c2pt': t[t0:tf]}
        if (fit_correlation):
            fit_data_arr = {'c2pt': gv.gvar(data[t0:tf], cov_data[t0:tf, t0:tf])}
        else:
            fit_data_arr = {'c2pt': gv.gvar(data[t0:tf], cov_data[t0:tf])}
        return t_arr,fit_data_arr

    [t_start_1E,t_end_1E] = proper_chi2_win4twopt_fit_pall(
                                comm,
                                fited_data=joint_data['mean'],  corr_matrix=joint_data['cov'],
                                time_strt=fit_windows_start,    time_end=fit_windows_end,
                                func=ft_mdls_1E,                assemble_fit_data_func=assemble_non_joint_func,
                                r_chi=1.5,                      ini_val={ 'm_pi':0.1,'zwp':0.1 }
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
        p0 = { 'm_pi':0.01,'zwp':1.0 },
        debug = True,
        svdcut= 1e-8
                                    )
    if (rank==0):
        print(f"{func_name}:",fit_1e.format(True))
        # p1 = fit_1e.p    
    if (rank==0):
        print(f"{func_name}:thrid step, find the proper windows for the 2 states fitting.")
    comm.Barrier()

    ini_val_2E  = {'zwp':fit_1e.p['zwp'].mean,
                    'm_pi':fit_1e.p['m_pi'].mean,
                    'c1': -10,      'E1': fit_1e.p['m_pi'].mean+1.5}      #initial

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

    if (rank==0):
            print(f"{func_name}fifth step, fit the joint function to get ground state and exciting energy and matrix element.")
    comm.Barrier()

    t_arr = np.array(range(3*time))
    ini_val2E_joint = {  'm_pi': fit_2e.p['m_pi'].mean,
                        'zwp' : fit_2e.p['zwp'].mean,
                        'c1'  : fit_2e.p['c1'].mean,
                        'E1'  : fit_2e.p['E1'].mean,
                        'm_q' : 0.1,
                        'f_pi': 0.2,
                        'b1'  : 1,
                        'b2'  : 1}
    def assemble_fit_data_joint_func_temp(t_ary,fited_data,corr_matrix,win_start,win_end):
        return assemble_fit_data_joint_func(t_ary,fited_data,corr_matrix,win_start,win_end,time,resample_type)
    
    [t_start_joint,t_end_joint] = proper_chi2_win4twopt_fit_pall(
                                    comm,
                                    fited_data=joint_data['mean'],  corr_matrix=joint_data['cov'],
                                    time_strt=fit_windows_start,    time_end=fit_windows_end,
                                    func=fit_joint_function_2E,     assemble_fit_data_func=assemble_fit_data_joint_func_temp,
                                    r_chi=rq_chi2,                      ini_val=ini_val2E_joint
                                                                    )
    if (rank==0):
        print(f"{func_name}fifth step, fit the joint function to get preview parameters.")
    comm.Barrier()

    tsep_dctnry,date_tpc = assemble_fit_data_joint_func(t_arr,joint_data['mean'],joint_data['cov'],
                                                        t_start_joint,t_end_joint,time,fit_correlation)
    fit_joint_ave = lsqfit.nonlinear_fit(
                        data   = (tsep_dctnry, date_tpc),                #data to be fitted
                        fcn   = fit_joint_function_2E,                             #funcion to be fitted
                        # prior = ini_val1,
                        p0    = ini_val2E_joint,
                        debug = True,
                        svdcut= 1e-8
                                        )
    if (rank==0):
        print(f"{func_name}:",fit_joint_ave.format(True))
    if (abs(fit_joint_ave.p['m_pi'].mean-fit_joint_ave.p['E1'].mean)<0.05):
        print(f"{func_name}error: fit wrong!abs(fit_joint.p['m_pi'].mean-fit_joint.p['E1'].mean)<0.05")
        exit()


    if (rank==0):
        print(f"{func_name}fit the ever sample with the proper windows and previews parameters")
    ini_val_samples = {
                        'm_pi':fit_joint_ave.p['m_pi'].mean,
                        'zwp':fit_joint_ave.p['zwp'].mean,
                        'c1': fit_joint_ave.p['c1'].mean,
                        'E1': fit_joint_ave.p['E1'].mean,
                        'm_q':fit_joint_ave.p['m_q'].mean,
                        'f_pi':fit_joint_ave.p['f_pi'].mean,
                        'b1':fit_joint_ave.p['b1'].mean,
                        'b2':fit_joint_ave.p['b2'].mean}
    loc_task =MPI_task_distribution(num_task=joint_data['sample'].shape[0],size=mpisize)

    def excute_fit():
        for i in loc_task[rank]:
            tsep_dctnry,date_tpc = assemble_fit_data_joint_func(
                                        t_arr,joint_data['sample'][i,:],joint_data['cov'],
                                        t_start_joint,t_end_joint,time,fit_correlation
                                                                    )
            fit = lsqfit.nonlinear_fit(
                data  = (tsep_dctnry , date_tpc),         #data to be fitted
                fcn   = fit_joint_function_2E,                             #funcion to be fitted
                # prior = ini_val_samples,                            #initial value with error
                p0 = ini_val_samples,                               #initial value without error
                debug = True,
                svdcut= 1e-8
                                        )
            para=fit.p
            para['chi2'] = fit.chi2/fit.dof
            fit_result.append(para)
        return 0
    fit_result=[]
    excute_fit()
    if (rank==0):
        for process in range(1, mpisize):
            if (loc_task[process]!='none'):
                fit_result = fit_result + comm.recv(source=process, tag=245123562)
    else:
        if (loc_task[rank]!='none'):
            comm.send( fit_result, dest=0, tag=245123562 )
##collect the fitting result parameters.
    if (rank==0):
        arr_m_pi = np.array([fit_result[i]['m_pi'].mean for i in range(len(fit_result))])
        m_pi = gv.gvar(np.mean(arr_m_pi),err_factor*np.std(arr_m_pi))

        arr_m_q = np.array([fit_result[i]['m_q'].mean for i in range(len(fit_result))])
        m_q = gv.gvar(np.mean(arr_m_q),err_factor*np.std(arr_m_q))

        arr_zwp = np.array([fit_result[i]['zwp'].mean for i in range(len(fit_result))])
        zwp = gv.gvar(np.mean(arr_zwp),err_factor*np.std(arr_zwp))

        arr_f_pi = np.array([fit_result[i]['f_pi'].mean for i in range(len(fit_result))])
        f_pi = gv.gvar(np.mean(arr_f_pi),err_factor*np.std(arr_f_pi))

        arr_E1 = np.array([fit_result[i]['E1'].mean for i in range(len(fit_result))])
        E1 = gv.gvar(np.mean(arr_E1),err_factor*np.std(arr_E1))

        arr_c1 = np.array([fit_result[i]['c1'].mean for i in range(len(fit_result))])
        c1 = gv.gvar(np.mean(arr_c1),err_factor*np.std(arr_c1))

        arr_b1 = np.array([fit_result[i]['b1'].mean for i in range(len(fit_result))])
        b1 = gv.gvar(np.mean(arr_b1),err_factor*np.std(arr_b1))

        arr_b2 = np.array([fit_result[i]['b2'].mean for i in range(len(fit_result))])
        b2 = gv.gvar(np.mean(arr_b2),err_factor*np.std(arr_b2))
        # print(arr_b2)

        arr_chi2 = np.array([fit_result[i]['chi2'] for i in range(len(fit_result))])
        # print(arr_chi2)
        chi2 = gv.gvar(fit_joint_ave.chi2/fit_joint_ave.dof,((len(fit_result))/(len(fit_result)-1))**(1/2)*np.std(arr_chi2))


##effective mass 
        tl = np.linspace(start=(t_start_joint),stop=(t_end_joint-1),num=10*(t_end_joint-t_start_joint))
        print("func--x:",tl)
        func2pt = np.array([[0.0]*tl.shape[0]]*len(arr_m_pi))
        for i in range(len(arr_m_pi)):
            para = {'m_pi': arr_m_pi[i],'m_q':arr_m_q[i],'zwp':arr_zwp[i],'f_pi':arr_f_pi[i],'E1':arr_E1[i],'c1':arr_c1[i],'b1':arr_b1[i],'b2':arr_b2[i]}
            func2pt[i,:] = fit_joint_ave.fcn({'c2pt':tl},para)['joint']
##result
        result = {
            'p0':{'m_pi':m_pi,'m_q':m_q,'zwp':zwp,'f_pi':f_pi,'E1':E1,'c1':c1,'b1':b1,'b2':b2},
            'chi2':chi2,
            'fit_ave':fit_joint_ave,
            'windows':[t_start_joint,t_end_joint],
            'func2pt':func2pt,
            'functl':tl
            }
        print(result['p0'])
    # exit()

    comm.Barrier()
    if (rank==0):
        return result
    else:
        return {}



##-------------------------------------------------------------------------------------------------------------------------------------
##-------------------------------------------------------------------------------------------------------------------------------------
def joint_fit_fixwindows_2E_pall(
        comm, 
        tpc_PP_wp,         tpc_PP_ww,       tpc_AP_wp,
        fit_windows_start, fit_windows_end,
        z_p,               z_a):
    
    func_name = "joint_fit_fixwindows_2E_pall:"
    rank      = comm.Get_rank()
    mpisize   = comm.Get_size()
    tpc_PP_wp = comm.bcast(tpc_PP_wp,root=0)
    tpc_PP_ww = comm.bcast(tpc_PP_ww,root=0)
    tpc_AP_wp = comm.bcast(tpc_AP_wp,root=0)

    resample_type = tpc_PP_wp.resample_type
    if (rank ==0):                  
        print(f"{func_name}")


    def ft_mdls_1E(t_dctnry, p):     
        mdls = {}
        t   = t_dctnry['c2pt']
        mdls['c2pt'] = (p['zwp']/p['m_pi']) * np.exp(-p['m_pi']*timehalf) * np.cosh(p['m_pi']*(t-timehalf))
        return mdls

    def ft_mdls_2E(t_dctnry, p):     ##fitting function to be fitted
        mdls = {}
        t   = t_dctnry['c2pt']
        mdls['c2pt'] = (p['zwp']/p['m_pi']) * np.exp(-p['m_pi']*timehalf) * np.cosh(p['m_pi']*(t-timehalf))\
                    +p['c1']*np.exp(-p['E1']*timehalf)*np.cosh(p['E1']*(t-timehalf))
        return mdls

    def fit_joint_function_2E(t_dctnry, p):
        func = {'joint':[]}
        for t in t_dctnry['c2pt']:
            if (t<time):
                func['joint'].append(
                    (p['zwp']/p['m_pi']) * np.exp(-timehalf * p['m_pi']) * np.cosh(p['m_pi']*(t-timehalf)) \
                    + p['c1'] * np.exp(-timehalf*p['E1']) * np.cosh(p['E1']*(t-timehalf))
                    )
            elif((t<2*time)):
                func['joint'].append(
                    4*(zp/za) * (np.sinh(p['m_pi'])/p['m_pi']) * p['m_q'] + p['b1']*np.exp(-(t-time)*(p['E1']-p['m_pi']))
                    )
            else:
                func['joint'].append(
                    p['f_pi']*(p['m_pi']**2)/( 2*zp*p['m_q']*p['zwp']**(1/2) ) + p['b2']*np.exp(-(t-2*time)*(p['E1']-p['m_pi']))
                    )
        return func


    if (resample_type =='Jackknife'):
        numb_conf     = tpc_PP_wp.jack_cfunc_re.shape[0]
        err_factor    = np.sqrt(numb_conf-1)
        r_cfunc_PP_wp = tpc_PP_wp.jack_cfunc_re
        r_cfunc_PP_ww = tpc_PP_ww.jack_cfunc_re
        r_cfunc_AP_wp = tpc_AP_wp.jack_cfunc_re
    elif (resample_type =='Bootstrap'):
        numb_conf     = tpc_PP_wp.btstrp_cfunc_re.shape[0]
        err_factor    = np.sqrt(numb_conf/(numb_conf-1))
        r_cfunc_PP_wp = tpc_PP_wp.btstrp_cfunc_re
        r_cfunc_PP_ww = tpc_PP_ww.btstrp_cfunc_re
        r_cfunc_AP_wp = tpc_AP_wp.btstrp_cfunc_re
    else:
        print(f"meff_arcch_sample_pall: I don't know what's the resample style {resample_type}")
        exit()
    time = r_cfunc_PP_wp.shape[1]                                       #the size of time slice
    t_arr = np.array(range(time))
    timehalf = time//2
    za = z_a.mean
    zp = z_p.mean
    fit_correlation=1
    joint_data = {}
    joint_data = creat_joint_data(
        fit_correlation,r_cfunc_PP_wp,r_cfunc_AP_wp,r_cfunc_PP_ww,err_factor
                                    )
##----------------------------------------------------------------------------------------------------------------------
    if (rank==0):
        print(f"{func_name}:1.first step, find the proper windows for one state energy fitting.")
    comm.Barrier()


    def assemble_non_joint_func(t,data,cov_data,t0,tf):
        t_arr = {'c2pt': t[t0:tf]}
        if (fit_correlation):
            fit_data_arr = {'c2pt': gv.gvar(data[t0:tf], cov_data[t0:tf, t0:tf])}
        else:
            fit_data_arr = {'c2pt': gv.gvar(data[t0:tf], cov_data[t0:tf])}
        return t_arr,fit_data_arr
        # return assemble_fit_data_joint_func(t_ary,data,cov_data,t0,tf,time,0)
    

    [t_start_1E,t_end_1E] = proper_chi2_win4twopt_fit_pall(
                                comm,
                                fited_data=joint_data['mean'],  corr_matrix=joint_data['cov'],
                                time_strt=5,    time_end=timehalf-2,
                                func=ft_mdls_1E,                assemble_fit_data_func = assemble_non_joint_func,
                                r_chi=1.1,                      ini_val={ 'm_pi':0.1,'zwp':0.1 }
                                                                )
##----------------------------------------------------------------------------------------------------------------------
    if (rank==0):
        print(f"{func_name}:2.second step, fit the one state function to get ground state energy and matrix element.")
    comm.Barrier()
    tsep_dctnry,date_tpc = assemble_non_joint_func(
                                t_arr,joint_data['mean'],joint_data['cov'],t_start_1E,t_end_1E
                                                    )
    # if (rank==0):                                                
    fit_1e = lsqfit.nonlinear_fit(
        data  = (tsep_dctnry, date_tpc),                #data to be fitted
        fcn   = ft_mdls_1E,                             #funcion to be fitted
        # prior = ini_val1,
        p0 = { 'm_pi':1.21,'zwp':22.0 },
        debug = True,
        svdcut= 1e-8
                                    )
    if (rank==0):
        print(f"{func_name}:",fit_1e.format(True))
##----------------------------------------------------------------------------------------------------------------------
    if (rank==0):
        print(f"{func_name}:3.third step, fitting,no-joint, no-correlated .")
    comm.Barrier()
    ini_val_2E  = { 'zwp':fit_1e.p['zwp'].mean,
                    'm_pi':fit_1e.p['m_pi'].mean,
                    'c1': -10,      
                    'E1': fit_1e.p['m_pi'].mean+0.3
    }
    del fit_1e                                                           #initial
    tsep_dctnry,date_tpc = assemble_non_joint_func(
                                t_arr,joint_data['mean'],joint_data['cov'],fit_windows_start, fit_windows_end
                                                    )                                         
    fit_2e = lsqfit.nonlinear_fit(
                data  = (tsep_dctnry, date_tpc),                #data to be fitted
                fcn   = ft_mdls_2E,                             #funcion to be fitted
                # prior = ini_val1,
                p0 = ini_val_2E,
                debug = True,
                svdcut= 1e-8
                                    )
    if (rank==0):
        print(f"{func_name}:\n",fit_2e.format(True))
##----------------------------------------------------------------------------------------------------------------------
    if (rank==0):
        print(f"{func_name} 4.fourth step, fit 2E states with joint and correlation for average values")
    comm.Barrier()
    ini_val2E_joint = {  'm_pi': fit_2e.p['m_pi'].mean,
                        'zwp' : fit_2e.p['zwp'].mean,
                        'c1'  : fit_2e.p['c1'].mean,
                        'E1'  : fit_2e.p['E1'].mean,
                        'm_q' : 0.1,
                        'f_pi': 0.2,
                        'b1'  : 1,
                        'b2'  : 1}
    del fit_2e
    t_arr = np.array(range(3*time))
    tsep_dctnry,date_tpc = assemble_fit_data_joint_func(t_arr,joint_data['mean'],joint_data['cov'],
                                                        fit_windows_start,fit_windows_end,time,fit_correlation
                                                            )
    
    
    fit_joint_ave = lsqfit.nonlinear_fit(
                        data   = (tsep_dctnry, date_tpc),                #data to be fitted
                        fcn   = fit_joint_function_2E,                             #funcion to be fitted
                        # prior = ini_val1,
                        p0    = ini_val2E_joint,
                        debug = True,
                        svdcut= 1e-8
                                        )
    if (rank==0):
        print(f"{func_name}:",fit_joint_ave.format(True))
    if (abs(fit_joint_ave.p['m_pi'].mean-fit_joint_ave.p['E1'].mean)<0.05):
        print(f"{func_name}error: fit wrong!abs(fit_joint.p['m_pi'].mean-fit_joint.p['E1'].mean)<0.05")
        exit()
    comm.Barrier()
##----------------------------------------------------------------------------------------------------------------------
    if (rank==0):
        print(f"{func_name}:fit the ever sample with the proper windows and previews parameters")
    ini_val_samples = {
        'm_pi':fit_joint_ave.p['m_pi'].mean,
        'zwp':fit_joint_ave.p['zwp'].mean,
        'c1': fit_joint_ave.p['c1'].mean,
        'E1': fit_joint_ave.p['E1'].mean,
        'm_q':fit_joint_ave.p['m_q'].mean,
        'f_pi':fit_joint_ave.p['f_pi'].mean,
        'b1':fit_joint_ave.p['b1'].mean,
        'b2':fit_joint_ave.p['b2'].mean
    }
    loc_task =MPI_task_distribution(num_task=joint_data['sample'].shape[0],size=mpisize)

    def excute_fit():
        for i in loc_task[rank]:
            tsep_dctnry,date_tpc = assemble_fit_data_joint_func(
                                        t_arr,joint_data['sample'][i,:],joint_data['cov'],
                                        fit_windows_start,fit_windows_end,time,fit_correlation
                                                                    )
            fit = lsqfit.nonlinear_fit(
                data  = (tsep_dctnry , date_tpc),         #data to be fitted
                fcn   = fit_joint_function_2E,                             #funcion to be fitted
                # prior = ini_val_samples,                            #initial value with error
                p0 = ini_val_samples,                               #initial value without error
                debug = True,
                svdcut= 1e-8
                                        )
            para=fit.p
            para['chi2'] = fit.chi2/fit.dof
            fit_result.append(para)
        del fit
        gc.collect()
        return 0
    fit_result=[]

    t0 = timer()
    excute_fit()
    tf = timer()
    if rank ==0:
        print(f"{func_name}: excute_fit used time {tf-t0}.")
    if (rank==0):
        for process in range(1, mpisize):
            if (loc_task[process]!='none'):
                fit_result = fit_result + comm.recv(source=process, tag=245123562)
                print(f"{func_name}: reseive from rank {process}")
    else:
        if (loc_task[rank]!='none'):
            comm.send( fit_result, dest=0, tag=245123562 )
    comm.Barrier()
##collect the fitting result parameters.
    if (rank==0):
        arr_m_pi = np.array([fit_result[i]['m_pi'].mean for i in range(len(fit_result))])
        m_pi = gv.gvar(np.mean(arr_m_pi),err_factor*np.std(arr_m_pi))

        arr_m_q = np.array([fit_result[i]['m_q'].mean for i in range(len(fit_result))])
        m_q = gv.gvar(np.mean(arr_m_q),err_factor*np.std(arr_m_q))

        arr_zwp = np.array([fit_result[i]['zwp'].mean for i in range(len(fit_result))])
        zwp = gv.gvar(np.mean(arr_zwp),err_factor*np.std(arr_zwp))

        arr_f_pi = np.array([fit_result[i]['f_pi'].mean for i in range(len(fit_result))])
        f_pi = gv.gvar(np.mean(arr_f_pi),err_factor*np.std(arr_f_pi))

        arr_E1 = np.array([fit_result[i]['E1'].mean for i in range(len(fit_result))])
        E1 = gv.gvar(np.mean(arr_E1),err_factor*np.std(arr_E1))

        arr_c1 = np.array([fit_result[i]['c1'].mean for i in range(len(fit_result))])
        c1 = gv.gvar(np.mean(arr_c1),err_factor*np.std(arr_c1))

        arr_b1 = np.array([fit_result[i]['b1'].mean for i in range(len(fit_result))])
        b1 = gv.gvar(np.mean(arr_b1),err_factor*np.std(arr_b1))

        arr_b2 = np.array([fit_result[i]['b2'].mean for i in range(len(fit_result))])
        b2 = gv.gvar(np.mean(arr_b2),err_factor*np.std(arr_b2))
        # print(arr_b2)

        arr_chi2 = np.array([fit_result[i]['chi2'] for i in range(len(fit_result))])
        # print(arr_chi2)
        chi2 = gv.gvar(fit_joint_ave.chi2/fit_joint_ave.dof,((len(fit_result))/(len(fit_result)-1))**(1/2)*np.std(arr_chi2))

        
        chi_data = object.Chipt_mq_data()
        chi_data.initail(arr_m_pi,arr_m_q,arr_f_pi,arr_zwp)
        # chi_data = object.chipt_mq_data()
        # chi_data.initail(arr_m_pi,arr_m_q,arr_f_pi)
##effective mass 
        tl = np.linspace(start=(fit_windows_start),stop=(fit_windows_end-1),num=10*(fit_windows_end-fit_windows_start))
        print("func--x:",tl)
        func2pt = np.array([[0.0]*tl.shape[0]]*len(arr_m_pi))
        for i in range(len(arr_m_pi)):
            para = {'m_pi': arr_m_pi[i],'m_q':arr_m_q[i],'zwp':arr_zwp[i],'f_pi':arr_f_pi[i],'E1':arr_E1[i],'c1':arr_c1[i],'b1':arr_b1[i],'b2':arr_b2[i]}
            func2pt[i,:] = fit_joint_ave.fcn({'c2pt':tl},para)['joint']
##result
        result = {
            'p0':{'m_pi':m_pi,'m_q':m_q,'zwp':zwp,'f_pi':f_pi,'E1':E1,'c1':c1,'b1':b1,'b2':b2},
            'chi2':chi2,
            'fit_ave':fit_joint_ave,
            'windows':[fit_windows_start,fit_windows_end],
            'func2pt':func2pt,
            'functl':tl
            }
        print(result['p0'])
    # exit()

    comm.Barrier()
    if (rank==0):
        return result,chi_data
    else:
        return {},[]








