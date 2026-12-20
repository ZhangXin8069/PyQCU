import numpy as np
import gvar as gv
import pickle
import include.include_general as general

#------------------------------------------------------------------------------------------------------------------------------------
def joint_chipt_novulome(inp, p):     ##fitting function to be fitted
    func = {'m_pi2':[],  'F_pi':[]}      
    lam = 4 * np.pi * p['F']
    nf=2
    for i in np.array(range(inp['length'])):
        # print(i)
        yv = p['sigma']/(p['F']**2)/(lam**2)*inp['m_vq'][i]
        ys = p['sigma']/(p['F']**2)/(lam**2)*inp['m_sq'][i]

        func['m_pi2'].append(
                2* lam**2 *yv*(1  + p['cm0']*inp['lattice'][i]**1 +p['cm']*inp['lattice'][i]**2 )\
                                *(1+2/nf*( (2*yv-ys)*np.log(2*yv)+ (yv-ys) ) + 2*yv*(2*p['a8']-p['a5']) + 2*ys*nf*(2*p['a6']-p['a4']))
                                )
        func['F_pi'].append(
                ( p['F'] * (1 +p['cf']*inp['lattice'][i]**2) \
                                *( 1 - nf/2*(yv+ys)*np.log(yv+ys) + p['a5']*yv + p['a4']*nf*ys  )
                    )        ) 
    return func


def chi2_nocorrelated(inp1,inp2,dof):#------------------------------------------------------------------------------------------------------------------------------------
    chi2=0
    inp=inp1-inp2
    inp_ave = np.ones_like(inp)
    inp_err = np.ones_like(inp)
    for i in range(inp.shape[0]):
        inp_ave[i]=inp1[i].mean-inp2[i].mean
        inp_err[i]=(inp1[i].sdev**2+inp2[i].sdev**2)**(1/2)
        chi2 = chi2+((inp_ave[i])/(inp_err[i]))**2
    chi2 = chi2/dof
    return chi2


def fit_chipt_boostrap(comm,channel,data, cfg_name_arr,
                        lattice, length,
                        zc,za,
                        sea_loc,
                        fit_type):
    import lsqfit
    from include.include_MPI_tool import MPI_task_distribution
    import include.include_information_clover as info_clover
    clover_info = info_clover.Information_clover() 


    def joint_chipt_vulome_meas(inp, p):     ##fitting function to be fitted ----------------------------------------------------------------------------------
        # func = {'m_pi2':[],  'F_pi':[]}      
        
        func = { } 
        lam = 4 * np.pi * p['F']
        nf=2
        # eta_s_phy = 0.68989                                            #BMW result 0.68989(49)GeV
        eta_s_phy = 0.6852                                            #BMW result 0.68989(49)GeV
        for i in np.array(range(inp['length'])):
            alpha = clover_info.setup['alpha'][int(i/3)]
            # print(i,alpha)

            yv = p['sigma']/(p['F']**2)/(lam**2)*inp['m_vq'][i]
            ys = p['sigma']/(p['F']**2)/(lam**2)*inp['m_sq'][i]   
            if fit_type=="a2":
                mcor_a =   (1 + p['c_a']*inp['lattice'][i]**2)
                fcor_a =   (1 + p['d_a']*inp['lattice'][i]**2)
            elif fit_type=="axalpha":
                mcor_a =   (1 + p['c_alpha']*inp['lattice'][i]*alpha)
                fcor_a =   (1 + p['d_alpha']*inp['lattice'][i]*alpha)
            elif fit_type=="a2_plus_axalpha":
                mcor_a =   (1 + p['c_alpha']*inp['lattice'][i]*alpha + p['c_a']*inp['lattice'][i]**2  )
                fcor_a =   (1 + p['d_alpha']*inp['lattice'][i]*alpha + p['d_a']*inp['lattice'][i]**2  )
            else:
                print(general.get_func_name(), f"there is no {fit_type} case, please check fit_type.") 
                raise ValueError
            mcor_v_s = (1 + p['c_l']*np.exp(-inp['pi'][i]*inp['L'][i]/0.1973)-p['c_s']*(eta_s_phy**2-inp['m_etas'][i]**2))
            fcor_v_s = (1 + p['d_l']*np.exp(-inp['pi'][i]*inp['L'][i]/0.1973)-p['d_s']*(eta_s_phy**2-inp['m_etas'][i]**2))
            # print(general.get_func_name(),":",fit_type)
            mcor = mcor_a*mcor_v_s
            fcor = fcor_a*fcor_v_s
            
            if i%3==0:
                key ='m_pi2 in '+inp['cfg_name'][i]
                func[key] = \
                    [   2* lam**2 *yv\
                        *(1 + 2/nf*( (2*yv-ys)*np.log(2*yv)+ (yv-ys) ) + 2*yv*(2*p['a8']-p['a5']) + 2*ys*nf*(2*p['a6']-p['a4']))\
                        *mcor
                    ]

                key ='F_pi  in ' + inp['cfg_name'][i]
                func[key] = \
                    [( 
                        p['F'] \
                        *(1 - nf/2*(yv+ys)*np.log(yv+ys) + p['a5']*yv + p['a4']*nf*ys  )\
                        *fcor 
                    )]

            else:

                key ='m_pi2 in '+inp['cfg_name'][i]
                func[key].append(  
                    2* lam**2 *yv\
                    *(1+2/nf*( (2*yv-ys)*np.log(2*yv)+ (yv-ys) ) + 2*yv*(2*p['a8']-p['a5']) + 2*ys*nf*(2*p['a6']-p['a4']))\
                    *mcor
                )

                key ='F_pi  in ' + inp['cfg_name'][i]
                func[key].append(
                    p['F'] \
                    *(1 - nf/2*(yv+ys)*np.log(yv+ys) + p['a5']*yv + p['a4']*nf*ys  )\
                    *fcor
                )

        return func
 



 
    def assemble_chipt_data(length,quark,sea_quark,sea_s_quark,etas_sea,lattice,pi,f_pi,cfg_name):#------------------------------------------------------------------------------------------------------------------------------------
        keys = ['length','m_vq','m_sq','lattice','L','f_pi','pi','cfg_name']
        inp = {}
        oup = {}

        inp['lattice']  = lattice                   #fm
        inp['length']   = quark.shape[0]            #1
        inp['m_vq']     = quark                     #GeV
        inp['m_sq']     = sea_quark                 #GeV
        inp['m_ss']     = sea_s_quark               #GeV
        inp['L']        = length*inp['lattice']     #fm
        inp['f_pi']     = [a.mean for a in f_pi]    #GeV
        inp['pi']       = [a.mean for a in pi]      #GeV
        inp['cfg_name'] = cfg_name
        inp['m_etas']   = etas_sea


        for i in np.array(range(inp['length'])):
            if i%3==0:
                key ='m_pi2 in '+ inp['cfg_name'][i]
                oup[key]=[pi[i]**2]                   #np.array([a**2 for a in ])   
                key ='F_pi  in ' + inp['cfg_name'][i]
                oup[key]=[f_pi[i]*((1/2)**(1/2))]      #np.array([a/np.sqrt(2.0) for a in f_pi*lat2Gev])
                # oup[key]=[f_pi[i]]      #np.array([a/np.sqrt(2.0) for a in f_pi*lat2Gev])
            else:
                key ='m_pi2 in '+ inp['cfg_name'][i]
                oup[key].append(pi[i]**2)                   #np.array([a**2 for a in ])   
                key ='F_pi  in ' + inp['cfg_name'][i]
                oup[key].append(f_pi[i]*((1/2)**(1/2)))      #np.array([a/np.sqrt(2.0) for a in f_pi*lat2Gev])
                # oup[key].append(f_pi[i])      #np.array([a/np.sqrt(2.0) for a in f_pi*lat2Gev])
        
        return inp, oup

    def assemble_data(list,ave):                    #--------------------------------------------------------------------------------------------------------
        err_pi   = np.array([[0.0]*3]*11)
        err_f_pi = np.array([[0.0]*3]*11)
        for i in range(11):                                                                 #i ensemble
            for j in range(3):                                                              #j valance lattice[33,4000]
                # print(lattice[3*i+j,:])
                err_pi[i][j]    = (statistics/(statistics-1))**(1/2)\
                                    *np.std(data[i][j].m_pi*0.1973/lattice[3*i+j,:])        
                err_f_pi[i][j]  = (statistics/(statistics-1))**(1/2)\
                                    *np.std( data[i][j].f_pi*0.1973/lattice[3*i+j,:]*za[3*i+j,:] )

        pi         = np.array([gv.gvar(0.0,0.0)]*(3*len(channel)))
        etas_sea   = np.array([gv.gvar(0.0,0.0)]*(3*len(channel)))
        sea_quark  = np.array([0.0]*(3*len(channel)))
        sea_s_quark= np.array([0.0]*(3*len(channel)))
        quark      = np.array([0.0]*(3*len(channel)))
        f_pi       = np.array([gv.gvar(0.0,0.0)]*(3*len(channel)))
        cfg_name   = np.array([gv.gvar(0.0,0.0)]*(3*len(channel)))
        aspace_arr = np.array([gv.gvar(0.0,0.0)]*(3*len(channel)))
        length_arr = np.array([0.0]*(3*len(channel)))

        num       = int(0)
        if (ave):
            for i in channel:                           #i ensemble
                for j in range(3):                      #j valance
                    # print(num)
                    aspace_arr[num] = np.mean(lattice[3*i+j,:])
                    lat2Gev         = 0.1973/np.mean(lattice[3*i+j,:])
                    pi[num]         = gv.gvar(
                        np.mean(data[i][j].m_pi*lat2Gev),err_pi[i][j]
                    )
                    etas_sea[num]   = np.mean(data[i][3+sea_loc_s[i]].m_pi*lat2Gev)
                    f_pi[num]       = gv.gvar(
                        np.mean(data[i][j].f_pi*lat2Gev*za[3*i+j,:]),err_f_pi[i][j]
                    )
                    quark[num]      = np.mean(data[i][j].m_quark*lat2Gev*zc[3*i+j,:])
                    sea_quark[num]  = np.mean(data[i][sea_loc[i]].m_quark*lat2Gev*zc[3*i+j,:])
                    sea_s_quark[num]= np.mean(data[i][3+sea_loc_s[i]].m_quark*lat2Gev*zc[3*i+j,:])
                    cfg_name[num]   = cfg_name_arr[i]
                    length_arr[num] = length[3*i+j]
                    num             = num+1
            print(quark)
            print(f_pi)
            print(pi)
        else:
            for i in channel:                         #i ensemble
                for j in range(3):                      #j valance
                    lat2Gev         = 0.1973/lattice[3*i+j,list]
                    pi[num]         = gv.gvar(data[i][j].m_pi[list]*lat2Gev, err_pi[i][j])
                    etas_sea[num]   = data[i][3+sea_loc_s[i]].m_pi[list]*lat2Gev
                    f_pi[num]       = gv.gvar(data[i][j].f_pi[list]*lat2Gev, err_f_pi[i][j])*za[3*i+j,list]
                    quark[num]      = data[i][j].m_quark[list]*lat2Gev*zc[3*i+j,list]
                    sea_quark[num]  = data[i][sea_loc[i]].m_quark[list]*lat2Gev*zc[3*i+j,list]
                    sea_s_quark[num]  = data[i][3+sea_loc_s[i]].m_quark[list]*lat2Gev*zc[3*i+j,list]
                    cfg_name[num]   = cfg_name_arr[i]
                    aspace_arr[num] = lattice[3*i+j,list]
                    length_arr[num] = length[3*i+j]
                    num             = num+1
        
        inp,fit_data = assemble_chipt_data(length_arr,quark,sea_quark,sea_s_quark,etas_sea,aspace_arr,pi,f_pi,cfg_name)
        return inp,fit_data
    #mainbody: -----------------------------------------------
    func_name="fit_chipt_boostrap"
    rank    = comm.Get_rank()
    root    = (rank==0)
    mpisize = comm.Get_size()
    if root:
        print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    # channel,data, cfg_name_arr, lattice, length,sea_loc
    channel     = comm.bcast(channel,root=0)
    data        = comm.bcast(data,root=0)
    cfg_name_arr= comm.bcast(cfg_name_arr,root=0)
    lattice     = comm.bcast(lattice,root=0)
    length      = comm.bcast(length,root=0)
    zc          = comm.bcast(zc,root=0)
    za          = comm.bcast(za,root=0)
    sea_loc     = comm.bcast(sea_loc,root=0)
    channel_num = len(channel)
    statistics  = data[0][0].m_pi.shape[0]
    err_fatctor = statistics/(statistics-1)
    sea_loc_s = np.array([2,0,0,0,0,2,0,0,0,0,0])

    if rank==0:
        print(f"{func_name}:firstly, we fit the average value to get the center result.")

    if fit_type=="a2":
        ini_val_v = {
            'F':1, 'sigma':1, 
            'a4':1,'a5':1,'a6':1, 'a8':1,
            'c_a':1,'c_l':1,'c_s':1,
            'd_a':1,'d_l':1,'d_s':1
        } 
    elif fit_type=="axalpha": 
        ini_val_v = {
            'F':1, 'sigma':1, 
            'a4':1,'a5':1,'a6':1, 'a8':1,
            'c_alpha':1,'c_l':1,'c_s':1,
            'd_alpha':1,'d_l':1,'d_s':1
        } 
    if fit_type=="a2_plus_axalpha":
        ini_val_v = {
            'F':1, 'sigma':1, 
            'a4':1,'a5':1,'a6':1, 'a8':1,
            'c_alpha':1,'c_a':1,'c_l':1,'c_s':1,
            'd_alpha':1,'d_a':1,'d_l':1,'d_s':1
        } 

    if rank == 0:
        inp,fit_data = assemble_data(0,1)       #0: the serial number #1: wherther use the average to calcalate.
        # data = {'inp':inp,'out':fit_data}
        # pickle.dump(data,open('./fit_data','wb'))
        # print(inp)
        fit_ave_v = lsqfit.nonlinear_fit(
                    data  = (inp , fit_data),                         #data to be fitted
                    fcn   = joint_chipt_vulome_meas,                       #funcion to be fitted
                    # prior = ini_val1,
                    p0    = ini_val_v,                                #initial value without error
                    debug = True,
                    svdcut=1e-8
        )
        print(fit_ave_v.format(True))
        origin_dt = fit_ave_v.y
        fitre_dt = fit_ave_v.fcn(inp,fit_ave_v.p) 
        origin=[]
        fitre=[]
        for i in origin_dt:
            origin.extend(origin_dt[i])
            fitre.extend(fitre_dt[i])
        origin = np.array(origin)
        fitre  = np.array(fitre)
        # chi2 = chi2_nocorrelated(origin,fitre,fit_ave_v.dof)
        # print("the chi2 from the lsqfit:",fit_ave_v.chi2/fit_ave_v.dof)
        # print("the chi2 from function chi2_nocorrelated:",chi2)
    comm.Barrier()
    # exit()
    keys=list(ini_val_v.keys())         #['F','sigma','a4','a5','a6','a8','cm','cml','cf','cfl']
    fitresult={}
    for k in keys:
        fitresult[k] = []
        
    local_task = MPI_task_distribution(statistics,mpisize)
    for li in local_task[rank]:
        inp,fit_data = assemble_data(li,0)
        fit_v = lsqfit.nonlinear_fit(
            data  = (inp , fit_data),                         #data to be fitted
            fcn   = joint_chipt_vulome_meas,                       #funcion to be fitted
            # prior = ini_val1,
            p0    = ini_val_v,                                #initial value without error
            debug = True,
            svdcut=1e-8
        )
        for k in keys:
            fitresult[k].append(fit_v.p[k].mean)
    if rank ==0:
        for process in range(1,mpisize):
            temp_fitresult = comm.recv(source=process, tag=823445)
            for k in keys:
               fitresult[k].extend(temp_fitresult[k])
    else:
        comm.send(fitresult,dest=0,tag=823445)         
        return None

    if rank==0:
        print("-------------------------------------------------------------------")
        for k in keys:
            print("{:^15}".format(k),end='')
        print("\n",end='')
        for k in keys:
            print("{:^15}".format(gv.gvar(np.mean(fitresult[k]),np.std(fitresult[k]))),end='')
        print("\n",end='')
        print("-------------------------------------------------------------------")
    if rank==0:
        dir_res={}
        for k in keys:
            dir_res[k] = fitresult[k] 

        print(general.get_func_name(),":finished successfully!","\n",
                "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<",
                "\n"
        )
        return dir_res

