import numpy as np, numpy
import gvar as gv
from include.MPI.include_MPI_tool import MPI_task_distribution

def meff_log(r_cfunc):
    ax_confg= 0
    ax_time = 1
    numb_conf = r_cfunc.shape[ax_confg]
    time = r_cfunc.shape[ax_time]
    timehalf = time//2
   
    r_cfunc_fwd = r_cfunc[: , 0:timehalf+1]   #0:36
    r_cfunc_bwd = r_cfunc[: , timehalf:][:,::-1]   # 71:36   切片的切片
    r_cfunc_ave = (r_cfunc_fwd[:,1:] + r_cfunc_bwd[:,0:])/2  

    m_eff_fwd_log = np.log(r_cfunc_fwd[: , 0:-1]/r_cfunc_fwd[: , 1:] ) 
    m_eff_bwd_log = np.log(r_cfunc_bwd[: , 0:-1]/r_cfunc_bwd[: , 1:] ) 

    bar_m_eff_fwd_log     = np.mean(m_eff_fwd_log,axis=ax_confg)
    err_bar_m_eff_fwd_log = np.sqrt(numb_conf-1)* np.std(m_eff_fwd_log,axis=ax_confg)
    bar_m_eff_bwd_log     = np.mean(m_eff_bwd_log,axis = ax_confg)
    err_bar_m_eff_bwd_log = np.sqrt(numb_conf-1)* np.std(m_eff_bwd_log,axis=ax_confg)

    bar_m_eff_log     = np.concatenate((bar_m_eff_fwd_log , bar_m_eff_bwd_log[::-1]),axis=0)
    err_bar_m_eff_log = np.concatenate((err_bar_m_eff_fwd_log , err_bar_m_eff_bwd_log[::-1]),axis=0)
    return np.array([gv.gvar(bar_m_eff_log[i],err_bar_m_eff_log[i]) for i in range(time-1)])

def meff_log_single(r_cfunc):
    """
        this is function for effective mass of 1-D date.
    """
    import numpy as np 
    import gvar as gv
    from scipy.optimize import fsolve
    
    m_eff_log = np.zeros(r_cfunc.shape[0]-1) 
    m_eff_log = np.log(r_cfunc[0:-1]/r_cfunc[1:] ) 

    return m_eff_log

def meff_log_multi(comm,r_cfunc,tl,err_factor,time):
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    r_cfunc = comm.bcast(r_cfunc,root=0)
    tl = comm.bcast(tl,root=0)
    nb = r_cfunc.shape[0]
    lentg = r_cfunc.shape[1]
    
    loc_task = task_distribution(num_task=nb, size=mpisize)
    m_eff_arcch = np.array([[0.0]*(lentg-1)]*len(loc_task[rank]))
    ii=0
    for i in loc_task[rank]:
        m_eff_arcch[ii,:] = meff_log_single(tl,r_cfunc[i,:],time)
        ii = ii+1
    if (rank==0):
        for process in range(1, mpisize):
            if (loc_task[process] != 'none'):
                m_eff_log = np.concatenate((m_eff_log,comm.recv(source = process, tag=662)),axis=0)
        bar_m_eff_arcch = np.mean(m_eff_arcch,axis=0)
        err_m_eff_arcch = err_factor * np.std(m_eff_arcch,axis=0)
        return tl[0:-1]+0.5,np.array([gv.gvar(bar_m_eff_arcch[i],err_m_eff_arcch[i]) for i in range(bar_m_eff_arcch.shape[0])])
    else:
        comm.send( m_eff_arcch, dest=0, tag=662 )
        del m_eff_arcch
        return [],[]

def meff_log_sample_pall(comm,Correlator,tcut):
    import numpy as np 
    import gvar as gv
    from scipy.optimize import fsolve

    rank = comm.Get_rank()
    mpisize = comm.Get_size()

    Correlator = comm.bcast(Correlator,root=0)
    if (Correlator.resample_type =='Jackknife'):
        numb_conf = Correlator.jack_cfunc_re.shape[0]
        r_cfunc = Correlator.jack_cfunc_re
        err_factor = np.sqrt(numb_conf-1)
    elif (Correlator.resample_type =='Bootstrap'):
        numb_conf = Correlator.btstrp_cfunc_re.shape[0]
        r_cfunc = Correlator.btstrp_cfunc_re
        err_factor = np.sqrt(numb_conf/(numb_conf-1))
    else:
        print(f"meff_arcch_sample_pall: I don't know what's the resample style {Correlator.resample_type}")
        exit()

    nb    = numb_conf
    lentg = r_cfunc.shape[1]
    time  = Correlator.size[3]
    
    tl        = np.array(range(time))[0:tcut]+0.5
    loc_task  = task_distribution(num_task=nb, size=mpisize)
    m_eff_log = np.array([[0.0]*(tl.shape[0]-1)]*len(loc_task[rank]))

    ii=0
    for i in loc_task[rank]:
        m_eff_log[ii,:] = meff_log_single(r_cfunc[i,0:tcut])
        ii = ii+1
    if (rank==0):
        for process in range(1, mpisize):
            if (loc_task[process] != 'none'):
                m_eff_log = np.concatenate((m_eff_log,comm.recv(source = process, tag=662)),axis=0)
                print(f"meff_log_sample_pall: reseive from rank {process}")
        bar_m_eff_log = np.mean(m_eff_log,axis=0)
        err_m_eff_log = err_factor * np.std(np.real(m_eff_log),axis=0)
        eff_mass = Eff_mass( )
        eff_mass.get_data(time_1D=tl[:-1], eff_mass_1d = [gv.gvar(bar_m_eff_log[i],err_m_eff_log[i]) for i in range(bar_m_eff_log.shape[0])])
        eff_mass.get_boots(bt_data_2D = m_eff_log)
        # return np.array([gv.gvar(bar_m_eff_log[i],err_m_eff_log[i]) for i in range(bar_m_eff_log.shape[0])])
        return eff_mass 
    else:
        comm.send( m_eff_log, dest=0, tag=662 )
        del m_eff_log
        return np.array([])



##-------------------------------------------------------------------------
def meff_arcch(r_cfunc):
    import numpy as np 
    import gvar as gv
    from scipy.optimize import fsolve

    ax_confg= 0
    ax_time = 1
    numb_conf = r_cfunc.shape[ax_confg]
    time = r_cfunc.shape[ax_time]
    timehalf = time//2

    t_ary = np.array(range(time-1))
    ini = 0.5*np.ones_like(t_ary)
    def eff_mass_eqn(c2pt):
        return lambda E0: (c2pt[:-1]/c2pt[1:]) - (np.cosh(E0*(time/2-t_ary)) / np.cosh(E0*(time/2-(t_ary+1))))
    
    def fndroot(eqnf,ini):
        sol = fsolve(eqnf,ini, xtol=1e-5)
        return sol

    m_eff_arcch = np.array([fndroot(eff_mass_eqn(c2pt),ini) for c2pt in r_cfunc])
    bar_m_eff_arcch = np.mean(m_eff_arcch,axis=0)
    err_m_eff_arcch = np.sqrt(numb_conf-1) * np.std(m_eff_arcch,axis=0)
    
    return np.array([gv.gvar(bar_m_eff_arcch[i],err_m_eff_arcch[i]) for i in range(time-1)])


def meff_arcch_single(t_lst,r_cfunc,time):
    import numpy as np 
    import gvar as gv
    from scipy.optimize import fsolve

    # r_cfunc = r_cfunc[1:]
    t_ary = t_lst

    timehalf = time//2
    
    ini = 0.3*np.ones(len(r_cfunc)-1)

    def eff_mass_eqn(c2pt):
        return lambda E0: (c2pt[:-1]/c2pt[1:]) - (np.cosh(E0*(timehalf-t_ary[:-1])) / np.cosh( E0*(timehalf-(t_ary[1:])) ) )
    
    def fndroot(eqnf,ini):
        sol = fsolve(eqnf,ini, xtol=1e-5)
        return sol

    m_eff_arcch = np.array(fndroot(eff_mass_eqn(r_cfunc),ini))
    
    i=0
    # while ((m_eff_arcch[0]  == ini[0]) and (m_eff_arcch[5]  == ini[5]) and (m_eff_arcch[10] == ini[10])):
    while ((m_eff_arcch[0]  == ini[0]) and (m_eff_arcch[5]  == ini[5]) ):
        ini = ini + 0.05
        m_eff_arcch = np.array(fndroot(eff_mass_eqn(r_cfunc),ini))
        i = i+1
        if (i==500):
            print("meff_arcch_single: exceed max iterations")
            print(r_cfunc)
            exit()
    return m_eff_arcch

def meff_arcch_multi(comm,r_cfunc,tl,err_factor,time):
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    r_cfunc = comm.bcast(r_cfunc,root=0)
    tl = comm.bcast(tl,root=0)
    nb = r_cfunc.shape[0]
    lentg = r_cfunc.shape[1]
    
    loc_task = task_distribution(num_task=nb, size=mpisize)
    m_eff_arcch = np.array([[0.0]*(lentg-1)]*len(loc_task[rank]))
    ii=0
    for i in loc_task[rank]:
        m_eff_arcch[ii,:] = meff_arcch_single(tl,r_cfunc[i,:],time)
        ii = ii+1
    if (rank==0):
        for process in range(1, mpisize):
            if (len(loc_task) != 'none'):
                m_eff_arcch = np.concatenate((m_eff_arcch,comm.recv(source = process, tag=662)),axis=0)
        bar_m_eff_arcch = np.mean(m_eff_arcch,axis=0)
        err_m_eff_arcch = err_factor * np.std(m_eff_arcch,axis=0)
        return tl[1:],np.array([gv.gvar(bar_m_eff_arcch[i],err_m_eff_arcch[i]) for i in range(bar_m_eff_arcch.shape[0])])
    else:
        comm.send( m_eff_arcch, dest=0, tag=662 )
        del m_eff_arcch
        return [],[]





def task_distribution(num_task,size):       ## size=mpisize
    import numpy as np
    if (num_task <= size):
        loc_task=['none']*size
        for c in range(size):
            if (c<num_task):
                loc_task[c] = [c]
    else:
        ntpc = num_task/size          #number of tasks for per cpu
        loc_task = [np.array( range(int(c*ntpc),int((c+1)*ntpc)) ) for c in range(size)]
    return loc_task

def meff_arcch_sample_pall(comm,Correlator,tcut):
    import numpy as np 
    import gvar as gv
    from scipy.optimize import fsolve

    rank = comm.Get_rank()
    mpisize = comm.Get_size()

    Correlator = comm.bcast(Correlator,root=0)
    if (Correlator.resample_type =='Jackknife'):
        numb_conf = Correlator.jack_cfunc_re.shape[0]
        r_cfunc = Correlator.jack_cfunc_re
        err_factor = np.sqrt(numb_conf-1)
    elif (Correlator.resample_type =='Bootstrap'):
        numb_conf = Correlator.btstrp_cfunc_re.shape[0]
        r_cfunc = Correlator.btstrp_cfunc_re
        err_factor = np.sqrt(numb_conf/(numb_conf-1))
    else:
        print(f"meff_arcch_sample_pall: I don't know what's the resample style {Correlator.resample_type}")
        exit()

    nb = numb_conf
    lentg = r_cfunc.shape[1]
    time = Correlator.size[3]
    
    tl = np.array(range(time))[0:tcut]
    loc_task = MPI_task_distribution(nb,mpisize,rank)
    m_eff_arcch = np.array([[0.0]*(tl.shape[0]-1)]*loc_task.shape[0])

    ii=0
    for i in loc_task:
        m_eff_arcch[ii,:] = meff_arcch_single(tl,r_cfunc[i,0:tcut],time)
        ii = ii+1
    if (rank==0):
        for process in range(1, mpisize):
            if (len(loc_task) != 0):
                m_eff_arcch = np.concatenate((m_eff_arcch,comm.recv(source = process, tag=662)),axis=0)
                print(f"meff_arcch_sample_pall: reseive from rank {process}")
        bar_m_eff_arcch = np.mean(m_eff_arcch,axis=0)
        err_m_eff_arcch = err_factor * np.std(m_eff_arcch,axis=0)
        eff_mass = Eff_mass()
        eff_mass.get_data(time_1D=tl[:-1], eff_mass_1d = [gv.gvar(bar_m_eff_arcch[i],err_m_eff_arcch[i]) for i in range(bar_m_eff_arcch.shape[0])])
        eff_mass.get_boots(bt_data_2D = m_eff_arcch)
        # return np.array([gv.gvar(bar_m_eff_arcch[i],err_m_eff_arcch[i]) for i in range(bar_m_eff_arcch.shape[0])])
        return eff_mass 
    else:
        comm.send( m_eff_arcch, dest=0, tag=662 )
        del m_eff_arcch
        return np.array([])


class Eff_mass():
    def get_data(self,time_1D, eff_mass_1d):
        self.time = numpy.array(time_1D)
        self.eff_mass = numpy.array(eff_mass_1d)
        if(self.time.shape[0] != self.eff_mass.shape[0]):
            print("error! Effective mass time length don't equal to effective mass.")
            print("this is time array:\n\t",self.time)
            print("this is effective mass array:\n\t",self.eff_mass)
            exit()
        return 0

    def get_boots(self,bt_data_2D):
        self.boots_eff_mass = bt_data_2D     #(cfg,time)
        if(self.boots_eff_mass.shape[1] != self.time.shape[0] ):
            print("error! self.bt_data_2D.shape[1] != self.time.shape[0] ")
            exit()
        return 0


    

