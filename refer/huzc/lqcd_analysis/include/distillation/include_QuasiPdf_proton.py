import include.include_general as general
from include.MPI.include_MPI_tool import  MPI_task_distribution,MPI_pass_numarr,MPI_get_eqv_task
import numpy as np,numpy
import include.distillation.include_distillation as distillation
from opt_einsum import contract
from time import time as timer
from include.include_phys import gamma
import pickle


def dstl_QuasiPDF_2pt_proton_mpiTsc(comm,*para,**k_para):
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    root = (rank==0)
    if root:
        print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    ##### parameter#####
    inp = {}
    inp['peram_dir']    = str("0")
    inp['eig_dir']      = str("0")
    inp['conf_id']      = int("0")
    inp['Nt']           = int(0)
    inp['Nx']           = int(0)
    inp['Nev1']         = int(0)
    inp['px']           = int(0)
    inp['py']           = int(0)
    inp['pz']           = int(0)
    inp['tseq']         = list([0])
    inp['save_folder']  = str("0")

    all_para = list(para) + list(k_para.values())
    if root:
        inp = general.pass_para(inp,all_para)
    inp = comm.bcast(inp,root=0)

    vvv_allt = distillation.vvv_mpi(
        comm,
        inp['eig_dir'],inp['conf_id'],
        inp['Nt'],inp['Nx'],inp['Nev1'],
        inp['px'],inp['py'],inp['pz']
    )

    # vdv_allt = distillation.VDV_mpi(
    #     comm,
    #     inp['eig_dir'],inp['conf_id'],inp['Nt'],inp['Nx'],
    #     inp['Nev1'],inp['px'],inp['py'],inp['pz']
    # )
    t000 = timer()
    vdv_allt = comm.bcast(vdv_allt,root=0) 
    tfff = timer()
    if root:
        print(general.get_func_name(),f":pass vdv use time {tfff-t000}")

    def pion_2pt_tsrc(tsrc,eig_max):
        twopt = numpy.zeros((eig_max,inp['Nt']),dtype=complex)
        peram_tsrc = distillation.readin_peram_tsrc_T(inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],int(tsrc))   
        # print(peram_tsrc.shape)
        twopt = numpy.zeros( (eig_max,inp['Nt']),dtype=complex )
        ################### excute contraction #######################
        for ie in range(eig_max):
            eig = ie + 1 
            anti_peram_tsrc=  contract("ab,tcblm,cd->tadlm",gamma(15),numpy.conj(peram_tsrc[:,:,:,:eig,:eig]),gamma(15))
            twopt[ie] = numpy.roll(
                contract( 
                    "ab, tbcyx,cd,tyz,tdazq,qx->t",
                    gamma(15),
                    anti_peram_tsrc[:,:,:,:eig,:eig],
                    gamma(15),
                    numpy.conj(vdv_allt[:,:eig,:eig]),peram_tsrc[:,:,:,:eig,:eig],
                    vdv_allt[tsrc,:eig,:eig]
                ),shift=-tsrc,axis=0
            )
        if tsrc==0:
            print(general.get_func_name(),":check two piont function with tsrc=0, for comparing with all tsrc result:")
            print(twopt)
        return twopt

    def pion_2pt_mpi(tlist,eig_max):
        if root:
            print(general.get_func_name(),":",f"Calculate 2pt for pion...")
        twopt = numpy.zeros( (eig_max,inp['Nt']),dtype=complex )
        it =-1
        for tsrc in tlist:
            it = it+1
            twopt = twopt + pion_2pt_tsrc(tsrc,eig_max)
            if root:
                print(general.get_func_name(),":",f"task {it} being done...")
                if tsrc ==0:
                    print(twopt[-1,:])
        if root:
            print(general.get_func_name(),"All tasks done in root!")
        comm.Barrier()
        if rank == 0:
            for process in range(1, mpisize):
                if (loc_task_list[0] != 'none'):
                    twopt   = twopt   + comm.recv(source=process, tag=19)
            print("2pt:\n",twopt[-1])
            return twopt
        else:
            comm.send(twopt,dest=0,tag=19)
        return 0

    #core caculater the pion 2pt
    twopt = pion_2pt_mpi(loc_task_list,inp['Nev1'])
    if root:
        file_name_2pt = inp['save_folder']  + f"/Pion_2pt_QuasiPdf_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}_eig{inp['Nev1']}.pkl"
        pickle.dump(twopt,open(file_name_2pt,'wb'))
        print(general.get_func_name(),f":save twopt into [{file_name_2pt}]")
    comm.Barrier()

    if root:
        print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    return 0



def dstl_QuasiPDF_2pt_proton_mpiTsk(comm,*para,**k_para):
    import include.distillation.include_distillation as distillation
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    root = (rank==0)
    if root:
        tstart = timer()
        print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    ##### parameter#####
    inp = {}
    inp['peram_dir']    = str("0")
    inp['eig_dir']      = str("0")
    inp['conf_id']      = int("0")
    inp['Nt']           = int(0)
    inp['Nx']           = int(0)
    inp['Nev1']         = int(0)
    inp['px']           = int(0)
    inp['py']           = int(0)
    inp['pz']           = int(0)
    inp['save_folder']  = str("0")
    #*pass parameter*#
    all_para = list(para) + list(k_para.values())
    if root:
        inp = general.pass_para(inp,all_para)
    inp = comm.bcast(inp,root=0)
    eig_max = inp['Nev1']

    #* calculate VDV, and store in process root

    vvv_snk_all = distillation.vvv_mpi(
        comm,
        inp['eig_dir'],inp['conf_id'],
        inp['Nt'],inp['Nx'],inp['Nev1'],
        inp['px'],inp['py'],inp['pz']
    )
    if inp['px']==0 and inp['py']==0 and inp['pz']==0:
        vvv_src_all = vvv_snk_all
    else:
        vvv_src_all = distillation.vvv_mpi(
            comm,
            inp['eig_dir'],inp['conf_id'],
            inp['Nt'],inp['Nx'],inp['Nev1'],
            inp['px'],inp['py'],inp['pz']
        )

