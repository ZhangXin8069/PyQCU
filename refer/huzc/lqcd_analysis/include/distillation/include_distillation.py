# import include.include_general as general
from include import include_general as general
from include.MPI.include_MPI_tool import  MPI_task_distribution,MPI_pass_numarr

import math
import numpy as np,numpy
from time import time as timer,time
from opt_einsum import contract


def readin_peram(comm,*para,**k_para):  # One less parameter compared to pervious verison(t_source)
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    root = (rank==0)
        ##### parameter#####
    inp_para = {}
    inp_para['peram_dir'] = str("0")
    inp_para['conf_id'] = int("0")
    inp_para['Nt'] = int(0)
    inp_para['Nev1'] = int(0)
    all_para = list(para)+list(k_para.values())
    if root: inp_para = general.pass_para(inp_para,all_para)
    inp_para = comm.bcast(inp_para,root=0)
    peram_dir   = inp_para['peram_dir'] 
    conf_id     = inp_para['conf_id']
    Nt          = inp_para['Nt'] 
    Nev1        = inp_para['Nev1'] 
    ##### parameter#####
    
    peram_cpu_all = np.zeros(
        (Nt, Nt, 4, 4, Nev1, Nev1), dtype=complex
    )               # t_source, t_sink, d_sink, d_source, ev_sink, ev_source,  complex


    def read_tsrc(t_list):
        peram_loc_all = np.zeros((len(loc_task_list), Nt, 4, 4, Nev1, Nev1), dtype=complex)
        it=-1
        for t_source in t_list:
            it=it+1
            f = open("%s/perams.%s.0.%i" % (peram_dir, conf_id, t_source), "rb")
            peram = np.fromfile(f, dtype="f8")
            f.close()

            for d_source in range(1, 4):
                f = open(
                    "%s/perams.%s.%i.%i" % (peram_dir, conf_id, d_source, t_source), "rb"
                )
                temp = np.fromfile(f, dtype="f8")
                peram = np.append(peram, temp)
                temp = None
                f.close()
            peram_size = peram.size
            Nev = int(np.sqrt(peram_size / (4 * 4 * Nt * 2)))
            peram = peram.reshape(4, Nt, Nev, 4, Nev, 2)  # d_source, t_sink, ev_source, d_sink, ev_sink, complex
            peram = peram.transpose(1, 3, 0, 4, 2, 5)  # t_sink, d_sink, d_source, ev_sink, ev_source,  complex
            peram = peram[..., 0] + peram[..., 1] * 1j

            peram_loc_all[it] = peram[:, :, :, 0:Nev1, 0:Nev1]
            # print(rank,peram_loc_all)
        return peram_loc_all
            # peram_cpu_all[t_source] = np.roll(
            #     peram_cpu_all[t_source], -t_source, 0
            # )  # delta_t, d_sink, d_source, ev_sink, ev_source
    loc_task_list = MPI_task_distribution(Nt,mpisize,rank)
    print(loc_task_list)
    peram_loc_all=read_tsrc(loc_task_list)
    if rank == 0:
        for process in range(1, mpisize):
            if (loc_task_list[0] != 'none'):
                peram_loc_all = np.concatenate( (peram_loc_all,comm.recv(source=process, tag=19)),axis=0)
        return peram_loc_all
    else:
        comm.send(peram_loc_all,dest=0,tag=19)
        return 0

    # for t_source in range(0, Nt):
    #     f = open("%s/perams.%s.0.%i" % (peram_dir, conf_id, t_source), "rb")
    #     peram = np.fromfile(f, dtype="f8")
    #     f.close()

    #     for d_source in range(1, 4):
    #         f = open(
    #             "%s/perams.%s.%i.%i" % (peram_dir, conf_id, d_source, t_source), "rb"
    #         )
    #         temp = np.fromfile(f, dtype="f8")
    #         peram = np.append(peram, temp)
    #         temp = None
    #         f.close()
    #     peram_size = peram.size
    #     Nev = int(np.sqrt(peram_size / (4 * 4 * Nt * 2)))
    #     peram = peram.reshape(
    #         4, Nt, Nev, 4, Nev, 2
    #     )  # d_source, t_sink, ev_source, d_sink, ev_sink, complex
    #     peram = peram.transpose(
    #         1, 3, 0, 4, 2, 5
    #     )  # t_sink, d_sink, d_source, ev_sink, ev_source,  complex
    #     peram = peram[..., 0] + peram[..., 1] * 1j
    #     peram_cpu_all[t_source] = peram[:, :, :, 0:Nev1, 0:Nev1]
    #     peram_cpu_all[t_source] = np.roll(
    #         peram_cpu_all[t_source], -t_source, 0
    #     )  # delta_t, d_sink, d_source, ev_sink, ev_source
    # return peram_cpu_all

def readin_eigvecs_allts(eig_dir, Nev1, conf_id,Nt, Nx):
    eigvecs = np.load("%s/%s.eigenvector.npy" % (eig_dir,str(conf_id)))
    Nev = eigvecs.shape[1]
    eigen_new    =   np.zeros((Nt,Nev1,Nx,Nx,Nx,3))
    eigen_new    =   eigvecs[:,0:Nev,:,:,:,:]
    eigen_new    =   eigen_new.reshape(Nt,Nev1,3*Nx**3)
    eigen_return = np.zeros((Nt,3*Nx**3,Nev1))
    for t in range(Nt):
        eigen_return[t] = np.transpose(eigen_new[t])
    return eigen_return    #(t, NxNc, Nev)

##---------------------------------------------------------------------
##---------------------------------------------------------------------

def readin_eigvecs_dcu(eig_dir, t, Nev1, conf_id, Nx):
    f = open("%s/eigvecs_t%03d_%s" % (eig_dir, t, conf_id), "rb")
    eigvecs = np.fromfile(f, dtype="f8")
    eigvecs_size = eigvecs.size
    Nev = int(eigvecs_size / (Nx * Nx * Nx * 3 * 2))
    eigvecs = eigvecs.reshape(Nev, Nx * Nx * Nx * 3, 2)  #100 x 3V x 2
    eigvecs = eigvecs[..., 0] + eigvecs[..., 1] * 1j
    eigvecs = eigvecs[0:Nev1, :]
    eigvecs = np.transpose(eigvecs)
    return eigvecs

def readin_eigvecs_hu(eig_dir, t, Nev1, conf_id, Nx):
    file_name = "%s/eigvecs_t%03d_%s" % (eig_dir, t, conf_id)
    # f = open( "%s/eigvecs_t%03d_%s" % (eig_dir, t, conf_id), "rb")
    f = open( file_name, "rb")
    eigvecs = np.fromfile(f, dtype="f8")
    # print(general.get_func_name(),":read eig-vec from[",file_name,"]")
    eigvecs_size = eigvecs.size
    Nev = int(eigvecs_size / (Nx * Nx * Nx * 3 * 2))
    eigvecs = eigvecs.reshape(Nev, Nx * Nx * Nx * 3, 2)  #100 x 3V x 2
    eigvecs = eigvecs[..., 0] + eigvecs[..., 1] * 1j
    eigvecs = eigvecs[0:Nev1, :]
    # eigvecs = np.transpose(eigvecs)
    return eigvecs

def readin_eigvecs_etzyx3_mpi(comm,eig_dir,conf_id, Ne,Nt,Nx):
    t000=timer()
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    root = (rank==0)

    loc_task_list = MPI_task_distribution( Nt ,mpisize, rank)
    eigs = numpy.zeros( (Ne,len(loc_task_list),Nx**3*3), dtype=complex )
    it = -1
    for t in loc_task_list:
        it=it+1
        eigs[:,it,:] =  readin_eigvecs_hu(eig_dir,t,Ne,conf_id,Nx)
    comm.Barrier()


    if rank == 0:
        for process in range(1, mpisize):
            if (loc_task_list[0] != 'none'):
                eigs = np.concatenate( ( eigs , comm.recv(source=process, tag=159 )),axis=1)
        tfff=timer()
        print(general.get_func_name(),f":finished with {tfff-t000}")
        return eigs.reshape(Ne,Nt,Nx,Nx,Nx,3)
    else:
        comm.send(eigs,dest=0,tag=159)
        return None







def VDV_assemble(eig_dir, t, Nev1, conf_id, Nx, Px, Py, Pz):
    # Mom = np.array([Pz, Py, Px])
    Mom = np.array([Px, Py, Pz])
    Nc = 3
    exp_diag = np.zeros(Nx * Nx * Nx * Nc, dtype=complex) #3 x V x 2
    for z in range(0, Nx):
        for y in range(0, Nx):
            for x in range(0, Nx):
                # Pos = np.array([z, y, x])
                Pos = np.array([x, y, z])
                phase = np.exp(-np.dot(Mom, Pos) * 2 * math.pi * 1j / Nx )
                exp_diag[z * Nx * Nx * 3 + y * Nx * 3 + x * 3 + 0] = phase 
                exp_diag[z * Nx * Nx * 3 + y * Nx * 3 + x * 3 + 1] = phase 
                exp_diag[z * Nx * Nx * 3 + y * Nx * 3 + x * 3 + 2] = phase 
    eigvecs_cupy = readin_eigvecs_dcu( eig_dir, t, Nev1, conf_id, Nx )
    VDV_cupy = np.zeros((Nev1, Nev1), dtype=complex)
    VDV_cupy = np.matmul((np.conj(eigvecs_cupy).T * exp_diag), eigvecs_cupy)  ##matmul: matrix multiply
    return VDV_cupy


def VDV_contrac(eig_dir, t, Nev1, conf_id, Nx, Px, Py, Pz):
    Mom = np.array([Px, Py, Pz])
    Nc = 3
    phase_x = np.zeros(Nx * Nx * Nx * Nc, dtype=complex) #3 x V x 2
    for z in range(0, Nx):
        for y in range(0, Nx):
            for x in range(0, Nx):
                Pos = np.array([x, y, z])
                phase = np.exp(-np.dot(Mom, Pos) * 2 * math.pi * 1j / Nx )
                phase_x[z * Nx * Nx * 3 + y * Nx * 3 + x * 3 + 0] = phase 
                phase_x[z * Nx * Nx * 3 + y * Nx * 3 + x * 3 + 1] = phase 
                phase_x[z * Nx * Nx * 3 + y * Nx * 3 + x * 3 + 2] = phase 
    eig_vc = readin_eigvecs_dcu( eig_dir, t, Nev1, conf_id, Nx )
    from opt_einsum import contract
    vdv = contract("xa,x,xb->ab", numpy.conj(eig_vc), phase_x, eig_vc) 
    return vdv










##----------------------------------------------------------------------------------
def VDV_assemble_v2(eigen, Nev1, Nx, Px, Py, Pz):
    Mom = np.array([Pz, Py, Px])
    Nc = 3
    exp_diag = np.zeros(Nx * Nx * Nx * Nc, dtype=complex) #3 x V x 2
    for z in range(0, Nx):
        for y in range(0, Nx):
            for x in range(0, Nx):
                Pos = np.array([z, y, x])
                exp_diag[z * Nx * Nx * 3 + y * Nx * 3 + x * 3 + 0] = np.exp(
                    -np.dot(Mom, Pos) * 2 * math.pi * 1j / Nx
                )
                exp_diag[z * Nx * Nx * 3 + y * Nx * 3 + x * 3 + 1] = exp_diag[
                    z * Nx * Nx * 3 + y * Nx * 3 + x * 3
                ]
                exp_diag[z * Nx * Nx * 3 + y * Nx * 3 + x * 3 + 2] = exp_diag[
                    z * Nx * Nx * 3 + y * Nx * 3 + x * 3
                ]
    VDV = np.zeros((Nev1, Nev1), dtype=complex)
    VDV = np.matmul((np.conj(eigen).T * exp_diag), eigen)
    return VDV

##------------------------------------------------------------------------------
def VDV_mpi(comm,*para,**k_para):
    t000=timer()
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    root = (rank==0)
    ##### parameter#####
    inp = {}
    inp['eig_dir']      = str("0")
    inp['conf_id']      = int("0")
    inp['Nt']           = int(0)
    inp['Nx']           = int(0)
    inp['Nev1']         = int(0)
    inp['px']           = int(0)
    inp['py']           = int(0)
    inp['pz']           = int(0)
    all_para = list(para) + list(k_para.values())
    if root:
        inp = general.pass_para(inp,all_para)
    inp = comm.bcast(inp,root=0)

    loc_task_list = MPI_task_distribution(inp['Nt'] ,mpisize, rank)
    vdv_allt = np.zeros( [ len(loc_task_list), inp['Nev1'], inp['Nev1']], dtype=complex   )

    it = -1
    for t in loc_task_list:
        it=it+1
        # vdv_allt[it,:,:] = VDV_assemble(
        vdv_allt[it,:,:] = VDV_contrac(
            inp['eig_dir'],t,inp['Nev1'],
            inp['conf_id'],inp['Nx'],
            inp['px'],inp['py'],inp['pz']
        ) 

    if rank == 0:
        for process in range(1, mpisize):
            if (loc_task_list[0] != 'none'):
                vdv_allt = np.concatenate( (vdv_allt , comm.recv(source=process, tag=159)),axis=0)
        tfff=timer()
        print(general.get_func_name(),f":finished with {tfff-t000}")
        return vdv_allt
    else:
        comm.send(vdv_allt,dest=0,tag=159)
        return None
##------------------------------------------------------------------------------
##------------------------------------------------------------------------------
def VDV_link_tsrc(*para,**k_para):
    "this function is used to shift eigen vector, and return VdzV, z is the length of gauge link."
    t000=timer()
    ##### parameter#####
    inp = {}
    inp['gauge_field']  = numpy.array([0.0],dtype=complex)
    inp['vec']          = numpy.array([0.0],dtype=complex)  # (ne,z,y,x,c)
    inp['dir']          = str("xx")
    inp['Link_len']     = int(0)
    all_para = list(para) + list(k_para.values())
    inp = general.pass_para(inp,all_para)
    Ne = inp['vec'].shape[0]


    if not len(inp['gauge_field'].shape)==6:   ###(dir,z,y,x,c,c) 
        print(general.get_func_name(),":input gauge field dimision is not right.")
        raise TypeError

    if not len(inp['vec'].shape)==5:        ###(eig,z,y,x,c)
        print(general.get_func_name(),":input vector dimision is not right.")
        raise TypeError
    
        
    import include.gauge_field.shift as shift
    vec_sf = numpy.zeros_like(inp['vec'])
    for ie in range(Ne):
        vec_sf[ie] = shift.shift_3d( inp['gauge_field'], inp['vec'][ie], inp['dir'], int(inp['Link_len']) )
    # VdzV[ie]   = contract("azyxc,bzyxc->ab",numpy.conj(inp['vec']),vec_sf)

    VdzV = numpy.zeros((Ne,Ne), dtype=complex) 
    for ie in range(inp['vec'].shape[0]):
        # print(general.get_func_name(),f":ie={ie}")
        VdzV[ie]   = contract("zyxc,bzyxc->b",numpy.conj(inp['vec'][ie]),vec_sf)
    return VdzV

##------------------------------------------------------------------------------
def VDV_link_tsrc_mpi(comm,*para,**k_para):
    t000=timer()
    rank = int(comm.Get_rank())
    mpisize = int(comm.Get_size())
    root = (rank==0)
    ##### parameter#####
    if root:
        print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    inp = {}
    inp['eig_dir']      = str("0")
    inp['conf_id']      = int("0")
    inp['Nt']           = int(0)
    inp['Nx']           = int(0)
    inp['Nev1']         = int(0)
    inp['gauge_field_path'] = str("000")
    inp['dir']          = str("xx")
    inp['Link_len']     = int(0)
    all_para = list(para) + list(k_para.values())
    if root:
        inp = general.pass_para(inp,all_para)
    inp = comm.bcast(inp,root=0)

    import include.gauge_field.read_gauge as read_gauge
    gauge_field =  read_gauge.readGaugeLime(inp['gauge_field_path']) if root else None ###(Nd, Lt, Lz, Ly, Lx, Nc, Nc)
    if root:
        print(general.get_func_name(),f":read gauge filed from [{inp['gauge_field_path']}]")

    loc_task_list = MPI_task_distribution(inp['Nt'] ,mpisize, rank)
    len_loc = len(loc_task_list)
    list_len_loc = comm.gather(len_loc,root=0)
    max_loc_task = max(list_len_loc) if root else None
    max_loc_task = comm.bcast(max_loc_task,root=0)
    if root:
        print(general.get_func_name(),"the max number of task of process is ", max_loc_task)
    if root:
        print(general.get_func_name(),': the circle total steps is ',max_loc_task,'.')
    vzdv_allt = np.zeros( [ len(loc_task_list), inp['Nev1'], inp['Nev1'] ], dtype=complex )
    it = -1
    while it<(max_loc_task-1):
        it=it+1
        if (it<len(loc_task_list)):
            t = loc_task_list[it]
        else:
            t =-1
        gauge_t = MPI_pass_numarr(comm,gauge_field,int(t),1) 
        if not t==-1:
            eig_vec = readin_eigvecs_hu(inp['eig_dir'], int(t),inp['Nev1'],inp['conf_id'],inp['Nx'])
            eig_vec = eig_vec.reshape(inp['Nev1'],inp['Nx'],inp['Nx'],inp['Nx'],3)   ##(eig,Z,Y,X,C)
            ############ Task Core ###############
            vzdv_allt[it,:,:] = VDV_link_tsrc( gauge_t, eig_vec, inp['dir'],inp['Link_len'])
            ############ Task Core ###############
        if root:
            print(general.get_func_name(), "MPI: tast ",it ,loc_task_list," done!")
        comm.Barrier()
    if root:
        print(general.get_func_name(),':','core task done!')
    comm.Barrier()

    if root:
        for process in range(1, mpisize):
            vzdv_rec  = comm.recv(source=process, tag=159)
            print(general.get_func_name(),f":receive data with shape {vzdv_rec.shape} from {process}...")
            vzdv_allt = np.concatenate((vzdv_allt , vzdv_rec),axis=0)
        print(general.get_func_name(),f":receiving data done.")
        tfff=timer()
        print(general.get_func_name(),f":finished with {tfff-t000}")
        print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n")
        return vzdv_allt
    else:
        comm.send(vzdv_allt,dest=0,tag=159)
        return None
##------------------------------------------------------------------------------
def vZDv(comm,*para,**k_para):
    t000=timer()
    rank = int(comm.Get_rank())
    mpisize = int(comm.Get_size())
    root = (rank==0)
    ##### parameter#####
    if root:
        print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    inp = {}
    inp['eig_dir']      = str("0")
    inp['conf_id']      = int("0")
    inp['Nt']           = int(0)
    inp['Nx']           = int(0)
    inp['Nev1']         = int(0)
    inp['gauge_field_path'] = str("000")
    inp['dir']          = str("xx")
    inp['Link_len']     = int(0)
    all_para = list(para) + list(k_para.values())
    if root:
        inp = general.pass_para(inp,all_para)
    inp = comm.bcast(inp,root=0)

    import include.gauge_field.read_gauge as read_gauge
    import include.gauge_field.shift as shift
    gauge_field =  read_gauge.readGaugeLime(inp['gauge_field_path']) if root else None ###(Nd, Lt, Lz, Ly, Lx, Nc, Nc)
    if root:
        print(general.get_func_name(),f":read gauge filed from [{inp['gauge_field_path']}]")
    eigs = readin_eigvecs_etzyx3_mpi(comm,inp['eig_dir'],inp['conf_id'],inp['Nev1'],inp['Nt'],inp['Nx'])

    if root:
        eigs = eigs.reshape(inp['Nev1'],inp['Nt'],inp['Nx'],inp['Nx'],inp['Nx'],3)
        eigs_sf = numpy.zeros_like(eigs)
        for ne in range(inp['Nev1']):
            eigs_sf[ne] = shift.shift(gauge_field,eigs[ne],"Z",inp['Link_len'])
        print(eigs_sf.shape)
        vzdv = contract("etzyxc,Etzyxc->teE",numpy.conj(eigs),eigs_sf) 
    del eigs
    comm.Barrier()
    if root:
        print(general.get_func_name(),f":return the vzdv with shape {vzdv.shape}; (Nt,Ne,Ne)")
        return vzdv
    else:
        return None




##------------------------------------------------------------------------------
def VDV_mpi_v2(comm,*para,**k_para):
    t000=timer()
    rank = int(comm.Get_rank())
    mpisize = int(comm.Get_size())
    root = (rank==0)
    ##### parameter#####
    if root:
        print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    inp = {}
    inp['eig_dir']      = str("0")
    inp['conf_id']      = int("0")
    inp['Nt']           = int(0)
    inp['Nx']           = int(0)
    inp['Nev1']         = int(0)
    inp['px']           = int(0)
    inp['py']           = int(0)
    inp['pz']           = int(0)
    all_para = list(para) + list(k_para.values())
    if root:
        inp = general.pass_para(inp,all_para)
    inp = comm.bcast(inp,root=0)

    #read eigens and place on root
    eigens = readin_eigvecs_allts(
        inp['eig_dir']+'/',
        100,inp['conf_id'],
        inp['Nt'],inp['Nx']
    )  if root else None

    loc_task_list = MPI_task_distribution(inp['Nt'] ,mpisize, rank)
    len_loc = len(loc_task_list)
    list_len_loc = comm.gather(len_loc,root=0)
    max_loc_task = max(list_len_loc) if root else None
    max_loc_task = comm.bcast(max_loc_task,root=0)
    if root:
        print(general.get_func_name(),': the circle total steps is ',max_loc_task,'.')
    vdv_allt = np.zeros( [ len(loc_task_list), inp['Nev1'], inp['Nev1'] ], dtype=complex )
    it = -1
    while it<=max_loc_task:
        it=it+1
        if (it<len(loc_task_list)):
            t = loc_task_list[it]
        else:
            t =-1
        eig_vc = MPI_pass_numarr(comm,eigens,int(t),0) 
        if not t==-1:
            ############ Task Core ###############
            vdv_allt[it,:,:] = VDV_assemble_v2(
                eig_vc, inp['Nev1'], inp['Nx'],inp['px'],inp['py'],inp['pz']
            ) 
            ############ Task Core ###############
    if root:
        print(general.get_func_name(),':','core task done!')
    comm.Barrier()

    if rank == 0:
        for process in range(1, mpisize):
            # if ( not len(loc_task_list) == 0 ):
            vdv_rec  = comm.recv(source=process, tag=159)
            print(general.get_func_name(),f":receive data with shape {vdv_rec.shape} from {process}...")
            vdv_allt = np.concatenate((vdv_allt , vdv_rec),axis=0)
        print(general.get_func_name(),f":receiving data done.")
        tfff=timer()
        print(general.get_func_name(),f":finished with {tfff-t000}")
        print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n")
        return vdv_allt
    else:
        comm.send(vdv_allt,dest=0,tag=159)
        return None
##------------------------------------------------------------------------------
def readin_peram_tsrc(*para,**k_para):  # One less parameter compared to pervious verison(t_source)
    ##### parameter#####
    inp_para = {}
    inp_para['peram_dir']   = str("0")
    inp_para['conf_id']     = int(0)
    inp_para['Nt']          = int(0)
    inp_para['Nev1']        = int(0)
    inp_para['tsrc']        = int(0)

    all_para = list(para)+list(k_para.values())
    inp_para = general.pass_para(inp_para,all_para)

    peram_dir   = inp_para['peram_dir'] 
    conf_id     = inp_para['conf_id']
    Nt          = inp_para['Nt'] 
    Nev1        = inp_para['Nev1'] 
    ##### parameter#####

    def read_tsrc(t_source):
        peram_loc_all = np.zeros((1, Nt, 4, 4, Nev1, Nev1), dtype=complex)
        it=-1
        it=it+1
        f = open("%s/perams.%s.0.%i" % (peram_dir, conf_id, t_source), "rb")
        peram = np.fromfile(f, dtype="f8")
        f.close()
        for d_source in range(1, 4):
            f = open(
                "%s/perams.%s.%i.%i" % (peram_dir, conf_id, d_source, t_source), "rb"
            )
            temp = np.fromfile(f, dtype="f8")
            peram = np.append(peram, temp)
            temp = None
            f.close()
        peram_size = peram.size
        Nev = int(np.sqrt(peram_size / (4 * 4 * Nt * 2)))
        peram = peram.reshape(4, Nt, Nev, 4, Nev, 2)  # d_source, t_sink, ev_source, d_sink, ev_sink, complex
        peram = peram.transpose(1, 3, 0, 4, 2, 5)  # t_sink, d_sink, d_source, ev_sink, ev_source,  complex
        # peram = peram.transpose(1, 0, 3, 2, 4, 5)    # t_sink, d_souce, d_sink, ev_souce, ev_sink,    complex
        peram = peram[..., 0] + peram[..., 1] * 1j
        peram_loc_all[it] = peram[:, :, :, 0:Nev1, 0:Nev1]
        return peram_loc_all[0]

    return read_tsrc( inp_para['tsrc'] )

def readin_peram_tsrc_T(*para,**k_para):  # One less parameter compared to pervious verison(t_source)
    ##### parameter#####
    inp_para = {}
    inp_para['peram_dir']   = str("0")
    inp_para['conf_id']     = int(0)
    inp_para['Nt']          = int(0)
    inp_para['Nev1']        = int(0)
    inp_para['tsrc']        = int(0)

    all_para = list(para)+list(k_para.values())
    inp_para = general.pass_para(inp_para,all_para)

    peram_dir   = inp_para['peram_dir'] 
    conf_id     = inp_para['conf_id']
    Nt          = inp_para['Nt'] 
    Nev1        = inp_para['Nev1'] 
    ##### parameter#####

    def read_tsrc(t_source):
        peram_loc_all = np.zeros((1, Nt, 4, 4, Nev1, Nev1), dtype=complex)
        it=-1
        it=it+1
        f = open("%s/perams.%s.0.%i" % (peram_dir, conf_id, t_source), "rb")
        peram = np.fromfile(f, dtype="f8")
        f.close()
        for d_source in range(1, 4):
            f = open(
                "%s/perams.%s.%i.%i" % (peram_dir, conf_id, d_source, t_source), "rb"
            )
            temp = np.fromfile(f, dtype="f8")
            peram = np.append(peram, temp)
            temp = None
            f.close()
        peram_size = peram.size
        Nev = int(np.sqrt(peram_size / (4 * 4 * Nt * 2)))
        peram = peram.reshape(4, Nt, Nev, 4, Nev, 2)  # d_source, t_sink, ev_source, d_sink, ev_sink, complex
        # peram = peram.transpose(1, 3, 0, 4, 2, 5)  # t_sink, d_sink, d_source, ev_sink, ev_source,  complex
        peram = peram.transpose(1, 0, 3, 2, 4, 5)    # t_sink, d_souce, d_sink, ev_souce, ev_sink,    complex
        peram = peram[..., 0] + peram[..., 1] * 1j
        peram_loc_all[it] = peram[:, :, :, 0:Nev1, 0:Nev1]
        return peram_loc_all[0]

    return read_tsrc( inp_para['tsrc'] )


def readin_VVV_mpi(comm,VVV_dir,conf_id,Nt,Nx,Nev1, Px, Py, Pz):
    import numpy as np
    t000=timer()
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    root = (rank==0)

    loc_task_list = MPI_task_distribution(Nt ,mpisize, rank)
    vvv_loc = np.zeros([ len(loc_task_list),100,100, 100], dtype=complex)
    it = -1
    for t in loc_task_list:
        it = it +1
        f = open(
            "%s/VVV.t%03i.Px%iPy%iPz%i.conf%s" % (VVV_dir, t, Px, Py, Pz, conf_id), "rb"
        )
        temp = np.fromfile(f, dtype="f8")
        Nev  = int(np.cbrt(temp.size / 2))
        temp = temp.reshape(Nev, Nev, Nev, 2)
        temp = temp[..., 0] + temp[..., 1] * 1j
        temp = temp[0:Nev1, 0:Nev1, 0:Nev1]
        vvv_loc[it] = temp
        f.close()

    if rank == 0:
        for process in range(1, mpisize):
            if (loc_task_list[0] != 'none'):
                vvv_loc = np.concatenate( (vvv_loc, comm.recv(source=process, tag=290)),axis=0 )
        tfff = timer()
        print( general.get_func_name(), f":finished with {tfff-t000}")
        print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n")
        return vvv_loc
    else:
        comm.send(vvv_loc,dest=0,tag=290)
        return 0

def vvv_mpi(comm,*para,**k_para):
    t000=timer()
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    root = (rank==0)
    ##### parameter#####
    inp = {}
    inp['eig_dir']      = str("0")
    inp['conf_id']      = int("0")
    inp['Nt']           = int(0)
    inp['Nx']           = int(0)
    inp['Nev1']         = int(0)
    inp['px']           = int(0)
    inp['py']           = int(0)
    inp['pz']           = int(0)
    all_para = list(para)+list(k_para.values())
    if root:
        inp = general.pass_para(inp,all_para)
    inp = comm.bcast(inp,root=0)
    loc_task_list = MPI_task_distribution(inp['Nt'] ,mpisize, rank)
    # vdv_allt = np.zeros([ len(loc_task_list), 100, 100], dtype=complex)
    # ------------------------------------------------------------------------------
    
    MOM_list = []
    Nt = inp['Nt']
    Nx = inp['Nx']
    conf_id = inp['conf_id']
    Px = inp['px']
    Py = inp['py']
    Pz = inp['pz']
    Nev1 = inp['Nev1']
    eig_dir =  inp['eig_dir'] 
    eigvecs = readin_eigvecs_dcu(eig_dir, 0,Nev1, conf_id, Nx)
    # ------------------------------------------------------------------------------
    def read_eig4vvv(eig_dir, t, Nev1, conf_id, Nx):
        f = open("%s/eigvecs_t%03d_%s" % (eig_dir, t, conf_id), "rb")
        eigvecs = np.fromfile(f, dtype="f8")
    
        eigvecs_size = eigvecs.size
        Nev = int(eigvecs_size / (Nx * Nx * Nx * 3 * 2))
    
        eigvecs = eigvecs.reshape(Nev, Nx * Nx * Nx * 3, 2)  #100 x 3V x 2
        eigvecs = eigvecs[..., 0] + eigvecs[..., 1] * 1j
        eigvecs = eigvecs[0:Nev1, :]
        return eigvecs
    

    def phase_calc(Mom):
        phase_factor = np.zeros(Nx * Nx * Nx, dtype=complex)
        for z in range(0, Nx):
            for y in range(0, Nx):
                for x in range(0, Nx):
                    Pos = np.array([z, y, x])
                    phase_factor[z * Nx * Nx + y * Nx + x] = np.exp(
                        -np.dot(Mom, Pos) * 2 * np.pi * 1j / Nx
                    )
        return phase_factor
    vvv_allt = numpy.zeros((len(loc_task_list), Nev1, Nev1, Nev1), dtype=complex)
    if root:
        print(general.get_func_name(),':begin calculate VVV.')
    # for t in range(Nt):
    def vvv_1t(t,Pz,Py,Px):
        vvv= numpy.zeros((Nev1, Nev1, Nev1), dtype=complex)
        eigvecs = read_eig4vvv(eig_dir, t,  Nev1, conf_id, Nx)
        eigvecs = eigvecs.reshape(Nev1,Nx**3,3)
        phase_factor = phase_calc(np.array([Pz, Py, Px]))
        for xi in range(0, Nx):  # I did this becasue the intermediate array is too large for a single GPU to handle
            vvv += (
                contract(
                    "x,ax,bx,cx->abc",
                    phase_factor[xi * (Nx**2) : (xi + 1) * (Nx**2)],
                    eigvecs[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 0],
                    eigvecs[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 1],
                    eigvecs[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 2],
                )
                + contract(
                    "x,ax,bx,cx->abc",
                    phase_factor[xi * (Nx**2) : (xi + 1) * (Nx**2)],
                    eigvecs[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 1],
                    eigvecs[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 2],
                    eigvecs[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 0],
                )
                + contract(
                    "x,ax,bx,cx->abc",
                    phase_factor[xi * (Nx**2) : (xi + 1) * (Nx**2)],
                    eigvecs[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 2],
                    eigvecs[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 0],
                    eigvecs[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 1],
                )
                - contract(
                    "x,ax,bx,cx->abc",
                    phase_factor[xi * (Nx**2) : (xi + 1) * (Nx**2)],
                    eigvecs[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 2],
                    eigvecs[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 1],
                    eigvecs[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 0],
                )
                - contract(
                    "x,ax,bx,cx->abc",
                    phase_factor[xi * (Nx**2) : (xi + 1) * (Nx**2)],
                    eigvecs[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 0],
                    eigvecs[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 2],
                    eigvecs[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 1],
                )
                - contract(
                    "x,ax,bx,cx->abc",
                    phase_factor[xi * (Nx**2) : (xi + 1) * (Nx**2)],
                    eigvecs[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 1],
                    eigvecs[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 0],
                    eigvecs[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 2],
                )
            )
        # return  vvv
        # for xi in range(0, Nx):  # I did this becasue the intermediate array is too large for a single GPU to handle
        return  vvv
 
    it =-1
    for t in loc_task_list:
        it = it+1
        vvv_allt[it] = vvv_1t(t,Pz,Py,Px)
        if root:
            print(general.get_func_name(),": task in t",t,"done!")

    if rank == 0:
        for process in range(1, mpisize):
            if (loc_task_list[0] != 'none'):
                vvv_allt = np.concatenate( (vvv_allt , comm.recv(source=process, tag=159)),axis=0)
        tfff=timer()
        print(general.get_func_name(),f":finished with {tfff-t000}")
        return vvv_allt
    else:
        comm.send(vvv_allt,dest=0,tag=159)
        return 0
    # np.save(output_dir, VVV)
    # ed = time.time()
    # print("****************all complete , time used: %.3f s****************" % (ed - st))

def vvv_mpi_v2(comm,*para,**k_para):
    t000=timer()
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    root = (rank==0)
    if root:
        print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    ##### parameter#####
    inp = {}
    inp['eig_dir']      = str("0")
    inp['conf_id']      = int("0")
    inp['Nt']           = int(0)
    inp['Nx']           = int(0)
    inp['Nev1']         = int(0)
    inp['px']           = int(0)
    inp['py']           = int(0)
    inp['pz']           = int(0)
    all_para = list(para)+list(k_para.values())
    if root:
        inp = general.pass_para(inp,all_para)
    
    inp = comm.bcast(inp,root=0)
    loc_task_list = MPI_task_distribution(inp['Nt'] ,mpisize, rank)
    vdv_allt = np.zeros([ len(loc_task_list), inp['Nev1'], 100], dtype=complex)
    # ------------------------------------------------------------------------------
    
    MOM_list = []
    Nt = inp['Nt']
    Nx = inp['Nx']
    conf_id = inp['conf_id']
    Px = inp['px']
    Py = inp['py']
    Pz = inp['pz']
    Nev1 = inp['Nev1']
    # ------------------------------------------------------------------------------
    def read_eig4vvv(eig_dir, t, Nev1, conf_id, Nx):
        f = open("%s/eigvecs_t%03d_%s" % (eig_dir, t, conf_id), "rb")
        eigvecs = np.fromfile(f, dtype="f8")
    
        eigvecs_size = eigvecs.size
        Nev = int(eigvecs_size / (Nx * Nx * Nx * 3 * 2))
    
        eigvecs = eigvecs.reshape(Nev, Nx * Nx * Nx * 3, 2)  #100 x 3V x 2
        eigvecs = eigvecs[..., 0] + eigvecs[..., 1] * 1j
        eigvecs = eigvecs[0:Nev1, :]
        return eigvecs
    

    def phase_calc(Mom):
        phase_factor = np.zeros(Nx * Nx * Nx, dtype=complex)
        for z in range(0, Nx):
            for y in range(0, Nx):
                for x in range(0, Nx):
                    Pos = np.array([z, y, x])
                    phase_factor[z * Nx * Nx + y * Nx + x] = np.exp(
                        -np.dot(Mom, Pos) * 2 * np.pi * 1j / Nx
                    )
        return phase_factor

    eigens_ori = readin_eigvecs_allts(
        inp['eig_dir']+'/',
        100,inp['conf_id'],
        inp['Nt'],inp['Nx']
    )  if root else None            #(t, NxNc, Nev)
    if root:
        print('eigens_ori:',eigens_ori.shape)
    vvv_allt = numpy.zeros((len(loc_task_list), Nev1, Nev1, Nev1), dtype=complex)
    if root:
        print(general.get_func_name(),':begin calculate VVV.')
    def vvv_1t(t,Pz,Py,Px):
        vvv= numpy.zeros((Nev1, Nev1, Nev1), dtype=complex)
        eigvec       = MPI_pass_numarr(comm,eigens_ori,int(t),int(0))
        eig_T        = np.transpose(eigvec)          #(t, Nev, NxNc)
        eigvec_clo   = eig_T.reshape(Nev1,Nx**3,3)
        del eigvec,eig_T
        phase_factor = phase_calc(np.array([inp['pz'], inp['py'], inp['px']]))

        for xi in range(0, Nx):  # I did this becasue the intermediate array is too large for a single GPU to handle
            vvv += (
                contract(
                    "x,ax,bx,cx->abc",
                    phase_factor[ xi * (Nx**2) : (xi + 1) * (Nx**2)],
                    eigvec_clo[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 0],
                    eigvec_clo[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 1],
                    eigvec_clo[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 2],
                )
                + contract(
                    "x,ax,bx,cx->abc",
                    phase_factor[ xi * (Nx**2) : (xi + 1) * (Nx**2)],
                    eigvec_clo[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 1],
                    eigvec_clo[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 2],
                    eigvec_clo[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 0],
                )
                + contract(
                    "x,ax,bx,cx->abc",
                    phase_factor[ xi * (Nx**2) : (xi + 1) * (Nx**2)],
                    eigvec_clo[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 2],
                    eigvec_clo[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 0],
                    eigvec_clo[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 1],
                )
                - contract(
                    "x,ax,bx,cx->abc",
                    phase_factor[ xi * (Nx**2) : (xi + 1) * (Nx**2)],
                    eigvec_clo[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 2],
                    eigvec_clo[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 1],
                    eigvec_clo[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 0],
                )
                - contract(
                    "x,ax,bx,cx->abc",
                    phase_factor[ xi * (Nx**2) : (xi + 1) * (Nx**2)],
                    eigvec_clo[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 0],
                    eigvec_clo[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 2],
                    eigvec_clo[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 1],
                )
                - contract(
                    "x,ax,bx,cx->abc",
                    phase_factor[ xi * (Nx**2) : (xi + 1) * (Nx**2)],
                    eigvec_clo[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 1],
                    eigvec_clo[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 0],
                    eigvec_clo[:, xi * (Nx**2) : (xi + 1) * (Nx**2), 2],
                )
            )
        return  vvv
 
    it =-1
    for t in loc_task_list:
        it = it+1
        vvv_allt[it] = vvv_1t(t,Pz,Py,Px)
        if root:
            print(general.get_func_name(),": task in t",t,"done!")

    if rank == 0:
        for process in range(1, mpisize):
            if (loc_task_list[0] != 'none'):
                vvv_allt = np.concatenate( (vvv_allt , comm.recv(source=process, tag=159)),axis=0)
        tfff=timer()
        print(general.get_func_name(),f":finished with {tfff-t000}")
        print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n")
        return vvv_allt
    else:
        comm.send(vvv_allt,dest=0,tag=159)
        return None
