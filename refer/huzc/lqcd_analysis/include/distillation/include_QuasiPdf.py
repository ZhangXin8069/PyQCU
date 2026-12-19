import include.include_general as general
from include.MPI.include_MPI_tool import  MPI_task_distribution,MPI_pass_numarr,MPI_get_eqv_task
import numpy as np,numpy
import include.distillation.include_distillation as distillation
from opt_einsum import contract
from time import time as timer
from include.include_phys import gamma
import pickle

def dstl_QuasiPDF_2pt_pion_mpiTsc(comm,*para,**k_para):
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


    vdv_allt = distillation.VDV_mpi(
        comm,
        inp['eig_dir'],inp['conf_id'],inp['Nt'],inp['Nx'],
        inp['Nev1'],inp['px'],inp['py'],inp['pz']
    )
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




def dstl_QuasiPDF_2pt_pion_mpiTsk(comm,*para,**k_para):
    # import include.distll.include_distll as distll
    from . import include_distillation as distll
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
    vdv_snk_all = distll.VDV_mpi(
        comm,
        inp['eig_dir'],inp['conf_id'],inp['Nt'],inp['Nx'],
        inp['Nev1'],inp['px'],inp['py'],inp['pz']
    )

    vdv_src_all = distll.VDV_mpi(
        comm,
        inp['eig_dir'],inp['conf_id'],inp['Nt'],inp['Nx'],
        inp['Nev1'],-inp['px'],-inp['py'],-inp['pz']
    )

    #* alloc tast according to tsnk
    loc_task_list = MPI_task_distribution(inp['Nt'] ,mpisize,rank)
    len_loc       = len(loc_task_list)
    list_len_loc  = comm.gather(len_loc,root=0)
    max_loc_task  = max(list_len_loc) if root else None
    max_loc_task  = comm.bcast(max_loc_task,root=0)

    if root:
        print(general.get_func_name(),":",f"root get {len(loc_task_list)} tasks.")
    comm.Barrier()

    def contra_2pt_pion_fix_tstn(peram,vdv_src,vdv_snk):
        "the function be used to contract correlator. tsrc and tsnk be fix. output 1 dimension data with eigen number."
        core = numpy.zeros((eig_max),dtype = complex)
        anti_peram = contract("ab,cblm,cd -> adlm",gamma(15),numpy.conj(peram),gamma(15))
        for ie in range(eig_max):
            eig = ie + 1
            core[ie] =contract( 
                "ab, bcxy,cd,yz,daqz,qx->",
                gamma(15),
                anti_peram[:,:,:eig,:eig],
                gamma(15),
                vdv_snk[:eig,:eig],
                peram[:,:,:eig,:eig],
                numpy.conj(vdv_src[:eig,:eig])
            )
        return core

    def contra_2pt_pion_fix_tstn_v2(peram,vdv_src,vdv_snk):
        "the function be used to contract correlator. tsrc and tsnk be fix. output 1 dimension data with eigen number."
        core = numpy.zeros((eig_max),dtype = complex)
        anti_peram = contract("ab,cblm,cd -> adml",gamma(15),numpy.conj(peram),gamma(15))
        for ie in range(eig_max):
            eig = ie + 1
            core[ie] =contract( 
                "ab, bcxy,cd,yz,dazq,qx->",
                gamma(15),
                anti_peram[:,:,:eig,:eig],
                gamma(15),
                vdv_snk[:eig,:eig],
                peram[:,:,:eig,:eig],
                vdv_src[:eig,:eig]
            )
        return core


    def pion_2pt_tsrc_MpiTsn(tsrc):
        "the function is used to excute task in different MPI processes. return twopt with two dimension of (eig,tsnk)."
        if root:
            print(general.get_func_name(),f":begin function with t source is {tsrc}")
        twopt = numpy.zeros((eig_max,len_loc),dtype=complex)

        # peram_tsrc_alltsnk = distll.readin_peram_tsrc_T(inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],tsrc) if root else None
        peram_tsrc_alltsnk = distll.readin_peram_tsrc(inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],tsrc) if root else None
        peram_tsnk_loc = numpy.zeros((4,4,inp['Nev1'],inp['Nev1']))

        vdv_src = vdv_src_all[tsrc] if root else None
        vdv_src = comm.bcast(vdv_src,root=0)
        # vdv_snk = vdv_snk_all[tsrc] if root else None
        # vdv_snk = comm.bcast(vdv_src,root=0)

        it = -1
        while it<(max_loc_task-1):
            it=it+1
            if (it<len(loc_task_list)):
                t = loc_task_list[it]
            else:
                t =-1
            peram_tsnk_loc = MPI_pass_numarr(comm,peram_tsrc_alltsnk,int(t),0)
            vdv_snk = MPI_pass_numarr(comm,vdv_snk_all,int(t),0)
            ############ Task Core ###############
            if not t==-1:
                # twopt[:,it] = contra_2pt_pion_fix_tstn(peram_tsnk_loc,vdv_src,vdv_snk)
                twopt[:,it] = contra_2pt_pion_fix_tstn_v2(peram_tsnk_loc,vdv_src,vdv_snk)
            ############ Task Core ###############
            # if root:
            #     print(general.get_func_name(), ":MPI: task ",it ,loc_task_list," done!")
        comm.Barrier()

        if root:
            for process in range(1, mpisize):
                if (loc_task_list[0] != 'none'):
                    twopt   = numpy.concatenate( (twopt, comm.recv(source=process, tag=159)), axis=1)
            print(general.get_func_name(), ": End successful!")
            return numpy.roll(twopt,shift=-tsrc,axis=1)
        else:
            comm.send(twopt,dest=0,tag=159)
            return 0

    core = numpy.zeros((eig_max,inp['Nt']),dtype=complex) if root else 0
    for tsrc in range(inp['Nt']):
        core = core + pion_2pt_tsrc_MpiTsn(tsrc)
        if root:
            print(general.get_func_name(),f":tsrc {tsrc} done!")
        # break
    comm.Barrier()
    if root:
        # file_name_2pt = inp['save_folder']  + f"/Pion_2pt_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}_eig{inp['Nev1']}.pkl"
        file_name_2pt = inp['save_folder']  + f"/Pion_2pt_QuasiPdf_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}_eig{inp['Nev1']}.pkl"
        pickle.dump(core,open(file_name_2pt,'wb'))
        print(general.get_func_name(),f":save twopt into [{file_name_2pt}]")
        print(core[-1])
    if root:
        tend = timer()
        print(general.get_func_name(),f":finished successfully with {tend-tstart} seconds!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    comm.Barrier()
    return 0

def dstl_QuasiPDF_2pt_pion_mpiTsk(comm,*para,**k_para):
    # import include.distll.include_distll as distll
    from . import include_distillation as distll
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
    vdv_snk_all = distll.VDV_mpi(
        comm,
        inp['eig_dir'],inp['conf_id'],inp['Nt'],inp['Nx'],
        inp['Nev1'],inp['px'],inp['py'],inp['pz']
    )

    vdv_src_all = distll.VDV_mpi(
        comm,
        inp['eig_dir'],inp['conf_id'],inp['Nt'],inp['Nx'],
        inp['Nev1'],-inp['px'],-inp['py'],-inp['pz']
    )

    #* alloc tast according to tsnk
    loc_task_list = MPI_task_distribution(inp['Nt'] ,mpisize,rank)
    len_loc       = len(loc_task_list)
    list_len_loc  = comm.gather(len_loc,root=0)
    max_loc_task  = max(list_len_loc) if root else None
    max_loc_task  = comm.bcast(max_loc_task,root=0)

    if root:
        print(general.get_func_name(),":",f"root get {len(loc_task_list)} tasks.")
    comm.Barrier()

    def contra_2pt_pion_fix_tstn(peram,vdv_src,vdv_snk):
        "the function be used to contract correlator. tsrc and tsnk be fix. output 1 dimension data with eigen number."
        core = numpy.zeros((eig_max),dtype = complex)
        anti_peram = contract("ab,cblm,cd -> adlm",gamma(15),numpy.conj(peram),gamma(15))
        for ie in range(eig_max):
            eig = ie + 1
            core[ie] =contract( 
                "ab, bcxy,cd,yz,daqz,qx->",
                gamma(15),
                anti_peram[:,:,:eig,:eig],
                gamma(15),
                vdv_snk[:eig,:eig],
                peram[:,:,:eig,:eig],
                numpy.conj(vdv_src[:eig,:eig])
            )
        return core

    def contra_2pt_pion_fix_tstn_v2(peram,vdv_src,vdv_snk):
        "the function be used to contract correlator. tsrc and tsnk be fix. output 1 dimension data with eigen number."
        core = numpy.zeros((eig_max),dtype = complex)
        anti_peram = contract("ab,cblm,cd -> adml",gamma(15),numpy.conj(peram),gamma(15))
        for ie in range(eig_max):
            eig = ie + 1
            core[ie] =contract( 
                "ab, bcxy,cd,yz,dazq,qx->",
                gamma(15),
                anti_peram[:,:,:eig,:eig],
                gamma(15),
                vdv_snk[:eig,:eig],
                peram[:,:,:eig,:eig],
                vdv_src[:eig,:eig]
            )
        return core


    def pion_2pt_tsrc_MpiTsn(tsrc):
        "the function is used to excute task in different MPI processes. return twopt with two dimension of (eig,tsnk)."
        if root:
            print(general.get_func_name(),f":begin function with t source is {tsrc}")
        twopt = numpy.zeros((eig_max,len_loc),dtype=complex)

        # peram_tsrc_alltsnk = distll.readin_peram_tsrc_T(inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],tsrc) if root else None
        peram_tsrc_alltsnk = distll.readin_peram_tsrc(inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],tsrc) if root else None
        peram_tsnk_loc = numpy.zeros((4,4,inp['Nev1'],inp['Nev1']))

        vdv_src = vdv_src_all[tsrc] if root else None
        vdv_src = comm.bcast(vdv_src,root=0)
        # vdv_snk = vdv_snk_all[tsrc] if root else None
        # vdv_snk = comm.bcast(vdv_src,root=0)

        it = -1
        while it<(max_loc_task-1):
            it=it+1
            if (it<len(loc_task_list)):
                t = loc_task_list[it]
            else:
                t =-1
            peram_tsnk_loc = MPI_pass_numarr(comm,peram_tsrc_alltsnk,int(t),0)
            vdv_snk = MPI_pass_numarr(comm,vdv_snk_all,int(t),0)
            ############ Task Core ###############
            if not t==-1:
                # twopt[:,it] = contra_2pt_pion_fix_tstn(peram_tsnk_loc,vdv_src,vdv_snk)
                twopt[:,it] = contra_2pt_pion_fix_tstn_v2(peram_tsnk_loc,vdv_src,vdv_snk)
            ############ Task Core ###############
            # if root:
            #     print(general.get_func_name(), ":MPI: task ",it ,loc_task_list," done!")
        comm.Barrier()

        if root:
            for process in range(1, mpisize):
                if (loc_task_list[0] != 'none'):
                    twopt   = numpy.concatenate( (twopt, comm.recv(source=process, tag=159)), axis=1)
            print(general.get_func_name(), ": End successful!")
            return numpy.roll(twopt,shift=-tsrc,axis=1)
        else:
            comm.send(twopt,dest=0,tag=159)
            return 0

    core = numpy.zeros((eig_max,inp['Nt']),dtype=complex) if root else 0
    for tsrc in range(inp['Nt']):
        core = core + pion_2pt_tsrc_MpiTsn(tsrc)
        if root:
            print(general.get_func_name(),f":tsrc {tsrc} done!")
        # break
    comm.Barrier()
    if root:
        # file_name_2pt = inp['save_folder']  + f"/Pion_2pt_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}_eig{inp['Nev1']}.pkl"
        file_name_2pt = inp['save_folder']  + f"/Pion_2pt_QuasiPdf_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}_eig{inp['Nev1']}.pkl"
        pickle.dump(core,open(file_name_2pt,'wb'))
        print(general.get_func_name(),f":save twopt into [{file_name_2pt}]")
        print(core[-1])
    if root:
        tend = timer()
        print(general.get_func_name(),f":finished successfully with {tend-tstart} seconds!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    comm.Barrier()
    return 0



def dstl_pion_3pt(comm,*para,**k_para):

    import include.distillation.include_distillation as distillation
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


    #vdv calculate 
    vdv_allt = distillation.VDV_mpi(
        comm,
        inp['eig_dir'],inp['conf_id'],inp['Nt'],inp['Nx'],
        inp['Nev1'],inp['px'],inp['py'],inp['pz']
    )
    t000 = timer()
    vdv_allt = comm.bcast(vdv_allt,root=0) 
    tfff = timer()
    if root:
        print(general.get_func_name(),f":pass vdv use time {tfff-t000}")

    comm.Barrier()
    loc_task_list = MPI_task_distribution(inp['Nt'] ,mpisize,rank)
    if root:
        print(general.get_func_name(),":",f"root get {len(loc_task_list)} tasks.")
    comm.Barrier()
    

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
                    gamma(15),anti_peram_tsrc[:,:,:,:eig,:eig],gamma(15),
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
            # print(it)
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


    def pion_3pt_tsrc(tsrc,tseq,eig_max):
        tsnk = (tsrc + tseq)%inp['Nt']   ## here "delt" is more  appropriate
        
        peram_tsrc      = distillation.readin_peram_tsrc_T(inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],int(tsrc))   
        anti_peram_tsrc = contract("ab,tcblm,cd->tadlm",gamma(15),numpy.conj(peram_tsrc),gamma(15))
        peram_tsnk      = distillation.readin_peram_tsrc_T(inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],int(tsnk))   
        anti_peram_tsnk = contract("ab,tcblm,cd->tadlm",gamma(15),numpy.conj(peram_tsnk),gamma(15))
        peram_curt      = contract("tns, tabln,be,tezxs->tazlx",vdv_allt,peram_tsrc,gamma(8),anti_peram_tsnk)
        # Threept  = numpy.zore
        three    = numpy.zeros( (eig_max,inp['Nt']),dtype=complex )
        for ie in range(eig_max):
            eig = ie + 1
            three[ie] =numpy.roll(
                contract( 
                    "ab, bcyx,cd,yz,tdazq,qx->t",
                    gamma(15),
                    anti_peram_tsrc[tsnk,:,:,:eig,:eig],
                    gamma(15),
                    numpy.conj(vdv_allt[tsnk,:eig,:eig]),
                    peram_curt[:,:,:,:eig,:eig], 
                    vdv_allt[tsrc,:eig,:eig]
                ),shift=-tsrc,axis=0
            )
        return three


    def pion_3pt_tlist_mpi(tlist,tseq,eig_max):
        if root:
            print(general.get_func_name(),":",f"Calculate 3pt for pion...")
        threept    = numpy.zeros( (eig_max,inp['Nt']),dtype=complex )
        it = -1
        for tsrc in tlist:
            it = it + 1
            threept = threept + pion_3pt_tsrc(tsrc,tseq,eig_max)
            if root:
                print(general.get_func_name(),":",f"task {it} being done...")
        comm.Barrier()
        if rank == 0:
            for process in range(1, mpisize):
                if (loc_task_list[0] != 'none'):
                    threept   = threept   + comm.recv(source=process, tag=19)
            print(general.get_func_name(),"All tasks done in root!")
            print(threept[-1])
            return threept
        else:
            comm.send(threept,dest=0,tag=19)
        return 0

    #core caculater the pion 2pt
    twopt = pion_2pt_mpi(loc_task_list,inp['Nev1'])
    if root:
        file_name_2pt = inp['save_folder']  + f"/Pion_2pt_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}_eig{inp['Nev1']}.pkl"
        pickle.dump(twopt,open(file_name_2pt,'wb'))
        print(general.get_func_name(),f":save twopt into [{file_name_2pt}]")
    comm.Barrier()

    for tseq in inp['tseq']:
        if root:
            print(general.get_func_name(),f": calculate 3pt in tsep={tseq}")
        threept = pion_3pt_tlist_mpi(loc_task_list,int(tseq),inp['Nev1'])
        if root:
            file_name_3pt = inp['save_folder']  + f"/Pion_3pt_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}_tseq{tseq}_eig{inp['Nev1']}.pkl"
            pickle.dump(threept,open(file_name_3pt,'wb'))
            print(general.get_func_name(),f"save twopt into [{file_name_3pt}]")
    comm.Barrier()
    if root:
        print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    return 0





####################################
    # if rank == 0:
    #     for process in range(1, mpisize):
    #         if (loc_task_list[0] != 'none'):
    #             twopt   = twopt   + comm.recv(source=process, tag=19)
    #             threept = threept + comm.recv(source=process, tag=20)
    #     file_name_2pt = inp['save_folder']  + f"/Pion_2pt_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}.pkl"
    #     pickle.dump(twopt,open(file_name_2pt,'wb'))
    #     file_name_3pt = inp['save_folder']  + f"/Pion_3pt_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}_tseq{inp['tseq']}.pkl"
    #     pickle.dump(threept,open(file_name_3pt,'wb'))
    #     print( twopt/72   )
    #     print( threept/72 )
    #     print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    #     return 0
    # else:
    #     comm.send(twopt,dest=0,tag=19)
    #     comm.send(threept,dest=0,tag=20)
    # return 0




def dstl_pion_3pt_v2(comm,*para,**k_para):

    import include.distillation.include_distillation as distillation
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


    #vdv calculate 
    vdv_allt = distillation.VDV_mpi(
        comm,
        inp['eig_dir'],inp['conf_id'],inp['Nt'],inp['Nx'],
        inp['Nev1'],inp['px'],inp['py'],inp['pz']
    )
    t000 = timer()
    vdv_allt = comm.bcast(vdv_allt,root=0) 
    tfff = timer()
    if root:
        print(general.get_func_name(),f":pass vdv use time {tfff-t000}")

    comm.Barrier()
    loc_task_list = MPI_task_distribution(inp['Nt'] ,mpisize,rank)
    if root:
        print(general.get_func_name(),":",f"root get {len(loc_task_list)} tasks.")
    comm.Barrier()
    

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
                    gamma(15),anti_peram_tsrc[:,:,:,:eig,:eig],gamma(15),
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
            # print(it)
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


    def pion_3pt_tsrc(tsrc,tseq,eig_max):
        tsnk = (tsrc + tseq)%inp['Nt']   ## here "delt" is more  appropriate
        
        peram_tsrc      = distillation.readin_peram_tsrc_T(inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],int(tsrc))   
        anti_peram_tsrc = contract("ab,tcblm,cd->tadlm",gamma(15),numpy.conj(peram_tsrc),gamma(15))
        # create the perambulator from tcurr to tsnk. peram_tsnk means tsnk be fixed while tcurr loop Nt
        peram_tsnk      = numpy.zeros_like(peram_tsrc)
        for tcur in range(inp['Nt']):
            peram_curr= distillation.readin_peram_tsrc_T(inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],int(tcur))   
            peram_tsnk[tcur] = peram_curr[tsnk]
        peram_curt      = contract("tns, tabln,be,tezsx->tazlx",vdv_allt,peram_tsrc,gamma(8),peram_curr)
        # Threept  = numpy.zore
        three    = numpy.zeros( (eig_max,inp['Nt']),dtype=complex )
        for ie in range(eig_max):
            eig = ie + 1
            three[ie] =numpy.roll(
                contract( 
                    "ab, bcyx,cd,yz,tdazq,qx->t",
                    gamma(15),
                    anti_peram_tsrc[tsnk,:,:,:eig,:eig],
                    gamma(15),
                    numpy.conj(vdv_allt[tsnk,:eig,:eig]),
                    peram_curt[:,:,:,:eig,:eig], 
                    vdv_allt[tsrc,:eig,:eig]
                ),shift=-tsrc,axis=0
            )
        return three


    def pion_3pt_tlist_mpi(tlist,tseq,eig_max):
        if root:
            print(general.get_func_name(),":",f"Calculate 3pt for pion...")
        threept    = numpy.zeros( (eig_max,inp['Nt']),dtype=complex )
        it = -1
        for tsrc in tlist:
            it = it + 1
            threept = threept + pion_3pt_tsrc(tsrc,tseq,eig_max)
            if root:
                print(general.get_func_name(),":",f"task {it} being done...")
        comm.Barrier()
        if rank == 0:
            for process in range(1, mpisize):
                if (loc_task_list[0] != 'none'):
                    threept   = threept   + comm.recv(source=process, tag=19)
            print(general.get_func_name(),"All tasks done in root!")
            print(threept[-1])
            return threept
        else:
            comm.send(threept,dest=0,tag=19)
        return 0

    #core caculater the pion 2pt
    twopt = pion_2pt_mpi(loc_task_list,inp['Nev1'])
    if root:
        file_name_2pt = inp['save_folder']  + f"/Pion_2pt_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}_eig{inp['Nev1']}.pkl"
        pickle.dump(twopt,open(file_name_2pt,'wb'))
        print(general.get_func_name(),f":save twopt into [{file_name_2pt}]")
    comm.Barrier()

    for tseq in inp['tseq']:
        if root:
            print(general.get_func_name(),f": calculate 3pt in tsep={tseq}")
        threept = pion_3pt_tlist_mpi(loc_task_list,int(tseq),inp['Nev1'])
        if root:
            file_name_3pt = inp['save_folder']  + f"/Pion_3pt_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}_tseq{tseq}_eig{inp['Nev1']}_v2.pkl"
            pickle.dump(threept,open(file_name_3pt,'wb'))
            print(general.get_func_name(),f"save twopt into [{file_name_3pt}]")
    comm.Barrier()
    if root:
        print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    return 0





####################################
    # if rank == 0:
    #     for process in range(1, mpisize):
    #         if (loc_task_list[0] != 'none'):
    #             twopt   = twopt   + comm.recv(source=process, tag=19)
    #             threept = threept + comm.recv(source=process, tag=20)
    #     file_name_2pt = inp['save_folder']  + f"/Pion_2pt_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}.pkl"
    #     pickle.dump(twopt,open(file_name_2pt,'wb'))
    #     file_name_3pt = inp['save_folder']  + f"/Pion_3pt_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}_tseq{inp['tseq']}.pkl"
    #     pickle.dump(threept,open(file_name_3pt,'wb'))
    #     print( twopt/72   )
    #     print( threept/72 )
    #     print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    #     return 0
    # else:
    #     comm.send(twopt,dest=0,tag=19)
    #     comm.send(threept,dest=0,tag=20)
    # return 0










def Threept(comm,*para,**k_para):
    import include.distillation.include_distillation as distillation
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
    inp['tseq']         = int(0)
    inp['save_folder']  = str("0")

    all_para = list(para) + list(k_para.values())
    if root:
        inp = general.pass_para(inp,all_para)
    inp = comm.bcast(inp,root=0)


    #vdv calculate 
    vdv_allt = distillation.VDV_mpi(
        comm,
        inp['eig_dir'],inp['conf_id'],inp['Nt'],inp['Nx'],
        inp['Nev1'],inp['px'],inp['py'],inp['pz']
    )
    t000 = timer()
    vdv_allt = comm.bcast(vdv_allt,root=0) 
    tfff = timer()
    if root:
        print(general.get_func_name(),f":pass vdv use time {tfff-t000}")

    loc_task_list = MPI_task_distribution(inp['Nt'] ,mpisize,rank)
    if root:
        print(general.get_func_name(),":",f"root get {len(loc_task_list)} tasks.")
       
    def pion_tsrc(t_list):
        twopt    = numpy.zeros((inp['Nt']),dtype=complex)
        it=-1
        for tsrc in t_list:
            it = it +1
            if root:
                print(general.get_func_name(),":",f"task {it} being done...")
            peram_tsrc = distillation.readin_peram_tsrc_T(
                inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],
                int(tsrc)
            )   
            # print(peram_tsrc.shape)
            ################### excute contraction #######################
            anti_peram_tsrc=  contract(
                "ab,tcblm,cd->tadlm",
                gamma(15),numpy.conj(peram_tsrc),gamma(15),
            )
            twopt = twopt + numpy.roll(
                contract( 
                    "ab, tbcyx,cd,tyz,tdazq,qx->t",
                    gamma(15),
                    anti_peram_tsrc,
                    gamma(15),
                    numpy.conj(vdv_allt[:,:,:]),
                    peram_tsrc, 
                    vdv_allt[tsrc,:,:]
                ),shift=-tsrc,axis=0
            )

        print(general.get_func_name(),":",f"root get {len(loc_task_list)} tasks.")
       
    def pion_tsrc(t_list):
        twopt    = numpy.zeros((inp['Nt']),dtype=complex)
        it=-1
        for tsrc in t_list:
            it = it +1
            if root:
                print(general.get_func_name(),":",f"task {it} being done...")
                inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],
            if tsrc==0:
                print(general.get_func_name(),":check two piont function with tsrc=0, for comparing with all tsrc result:")
                print( twopt )
        return twopt

    def pion_3pt_tsrc(tsrc,tseq,eig_max):

        tsnk = (tsrc + tseq)%inp['Nt']   ## here "delt" is more  appropriate
        
        peram_tsrc = distillation.readin_peram_tsrc_T(
            inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],int(tsrc)
        )   
        anti_peram_tsrc   =  contract(
            "ab,tcblm,cd->tadlm",
            gamma(15),numpy.conj(peram_tsrc),gamma(15),
        )
        peram_tsnk = distillation.readin_peram_tsrc_T(
            inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],
            int(tsnk)
        )   
        anti_peram_tsnk   =  contract(
            "ab,tcblm,cd->tadlm",
            gamma(15),numpy.conj(peram_tsnk),gamma(15),
        )
        peram_curt = contract(
            "tns, tabln,be,tezxs->tazlx",
            vdv_allt,peram_tsrc,gamma(8),anti_peram_tsnk
        )
        # Threept  = numpy.zore
        three    = numpy.zeros( (eig_max,inp['Nt']),dtype=complex )
        for ie in range(eig_max):
            eig = ie + 1
            three[ie] =numpy.roll(
                contract( 
                    "ab, bcyx,cd,yz,tdazq,qx->t",
                    gamma(15),
                    anti_peram_tsrc[tsnk,:,:,:eig,:eig],
                    gamma(15),
                    numpy.conj(vdv_allt[tsnk,:eig,:eig]),
                    peram_curt[:,:,:,:eig,:eig], 
                    vdv_allt[tsrc,:eig,:eig]
                ),shift=-tsrc,axis=0
            )
        return three


    def pion_3pt_tlist_mpi(tlist,tseq,eig_max):
        if root:
            print(general.get_func_name(),":",f"Calculate 3pt for pion...")
        threept    = numpy.zeros( (eig_max,inp['Nt']),dtype=complex )
        it = -1
        print(tlist)
        for tsrc in tlist:
            it = it + 1
            threept = threept + pion_3pt_tsrc(tsrc,tseq,eig_max)
            if root:
                print(general.get_func_name(),":",f"task {it} being done...")
        if root:
            print(general.get_func_name(),"All tasks done in root!")
        return threept

    twopt   = pion_tsrc(loc_task_list)
    threept = pion_3pt_tlist_mpi(loc_task_list,inp['tseq'],inp['Nev1'])
    if rank == 0:
        for process in range(1, mpisize):
            if (loc_task_list[0] != 'none'):
                twopt   = twopt   + comm.recv(source=process, tag=19)
                threept = threept + comm.recv(source=process, tag=20)
        file_name_2pt = inp['save_folder']  + f"/Pion_2pt_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}.pkl"
        pickle.dump(twopt,open(file_name_2pt,'wb'))
        file_name_3pt = inp['save_folder']  + f"/Pion_3pt_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}_tseq{inp['tseq']}.pkl"
        pickle.dump(threept,open(file_name_3pt,'wb'))
        print( twopt/72   )
        print( threept/72 )
        print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
        return 0
    else:
        comm.send(twopt,dest=0,tag=19)
        comm.send(threept,dest=0,tag=20)
        return 0
##---------------------------------------------------------------------------------------
#










def dstl_pion_3pt_link(comm,*para,**k_para):
    "loop in tsrcs"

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
    inp['tseq']         = list([0])
    inp['cfg_path']     = str("0")
    inp['dir']          = str("xx")
    inp['Link_len']     = int(0)
    inp['save_folder']  = str("0")

    all_para = list(para) + list(k_para.values())
    if root:
        inp = general.pass_para(inp,all_para)
    inp = comm.bcast(inp,root=0)
    
    vzdv = distillation.VDV_link_tsrc_mpi(
        comm,
        inp['eig_dir'],inp['conf_id'],inp['Nt'],inp['Nx'],
        inp['Nev1'],inp['cfg_path'],inp['dir'],inp['Link_len'] 
    )
    vzdv = comm.bcast(vzdv,root=0)
    comm.Barrier()

    vdv_src_all = distillation.VDV_mpi(
        comm,
        inp['eig_dir'],inp['conf_id'],inp['Nt'],inp['Nx'],
        inp['Nev1'],-inp['px'],-inp['py'],-inp['pz']
    )
    vdv_src_all= comm.bcast(vdv_src_all,root=0)
    comm.Barrier()
    vdv_snk_all = distillation.VDV_mpi(
        comm,
        inp['eig_dir'],inp['conf_id'],inp['Nt'],inp['Nx'],
        inp['Nev1'],inp['px'],inp['py'],inp['pz']
    )
    vdv_snk_all= comm.bcast(vdv_snk_all,root=0)
    comm.Barrier()
    loc_task_list = MPI_task_distribution(inp['Nt'] ,mpisize,rank)

    if root:
        print(general.get_func_name(),":",f"root get {len(loc_task_list)} tasks.")
    comm.Barrier()
    
    def pion_3pt_tsrc(tsrc,tseq,eig_max):

        tsnk = (tsrc + tseq)%inp['Nt']   ## here "delt" is more  appropriate
        peram_tsrc      = distillation.readin_peram_tsrc(inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],int(tsrc))   
        anti_peram_tsrc = contract("ab,tcblm,cd->tadml",gamma(15),numpy.conj(peram_tsrc),gamma(15))
        peram_tsnk      = distillation.readin_peram_tsrc(inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],int(tsnk))   
        anti_peram_tsnk = contract("ab,tcblm,cd->tadml",gamma(15),numpy.conj(peram_tsnk),gamma(15))
        # peram_curt      = contract("tsn, tabln,be,tezxs->tazlx",vzdv,peram_tsrc,gamma(8),anti_peram_tsnk)
        three           = numpy.zeros( (eig_max,inp['Nt']),dtype=complex )
        print("huzhch,here")
        if root:
            print(general.get_func_name(),f": begin loop eigens, eigen_max = {eig_max}:")
        for ie in range(eig_max):
            # ie = eig_max-1
            eig = ie + 1
            peram_curt = contract(
                "tabln,tns,be,tezsx->tazlx",
                anti_peram_tsnk[:,:,:,:eig,:eig],
                vzdv[:,:eig,:eig],
                gamma(8),
                peram_tsrc[:,:,:,:eig,:eig],
            )

            three[ie] =numpy.roll(
                contract( 
                    "ab, bcij,cd,jk,tdakl,li->t",
                    gamma(15),
                    anti_peram_tsrc[tsnk,:,:,:eig,:eig],
                    gamma(15),
                    vdv_snk_all[tsnk,:eig,:eig],
                    peram_curt[:,:,:,:eig,:eig], 
                    vdv_src_all[tsrc,:eig,:eig]
                ),shift=-tsrc,axis=0
            )
            # break
        return three


    def pion_3pt_tlist_mpi(tlist,tseq,eig_max):
        if root:
            print(general.get_func_name(),":",f"Calculate 3pt for pion...")
        threept    = numpy.zeros( (eig_max,inp['Nt']),dtype=complex )
        it = -1
        for tsrc in tlist:
            it = it + 1
            threept = threept + pion_3pt_tsrc(tsrc,tseq,eig_max)
            if root:
                print(general.get_func_name(),":",f"task {it} being done...")
        comm.Barrier()
        if rank == 0:
            for process in range(1, mpisize):
                if (loc_task_list[0] != 'none'):
                    # temp = comm.recv(source=process, tag=19)
                    threept   = threept   + comm.recv(source=process, tag=19)
            print(general.get_func_name(),"All tasks done in root!")
            print(threept[-1])
            return threept
        else:
            comm.send(threept,dest=0,tag=19)
        return 0

    for tseq in inp['tseq']:
        if root:
            print(general.get_func_name(),f": calculate 3pt in tsep={tseq}")
        threept = pion_3pt_tlist_mpi(loc_task_list,int(tseq),inp['Nev1'])
        if root:
            file_name_3pt = inp['save_folder']  + f"/Pion_3pt_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}_{inp['dir']}link{inp['Link_len']}_tseq{tseq}_eig{inp['Nev1']}.pkl"
            pickle.dump(threept,open(file_name_3pt,'wb'))
            print(general.get_func_name(),f"save twopt into [{file_name_3pt}]")
    comm.Barrier()
    if root:
        # print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
        tend = timer()
        print(general.get_func_name(),f":finished successfully with {tend-tstart} seconds!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    return 0


def dstl_pion_3pt_link_MPItsnk(comm,*para,**k_para):
    "loop in tsnk"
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
    inp['tseq']         = list([0])
    inp['cfg_path']     = str("0")
    inp['dir']          = str("xx")
    inp['Link_len']     = int(0)
    inp['save_folder']  = str("0")

    all_para = list(para) + list(k_para.values())
    if root:
        inp = general.pass_para(inp,all_para)
    inp = comm.bcast(inp,root=0)
    
    vzdv = distillation.VDV_link_tsrc_mpi(
        comm,
        inp['eig_dir'],inp['conf_id'],inp['Nt'],inp['Nx'],
        inp['Nev1'],inp['cfg_path'],inp['dir'],inp['Link_len'] 
    )
    if root:
        print(vzdv.shape)
    # vzdv = comm.bcast(vzdv,root=0)
    comm.Barrier()

    vdv_src_all = distillation.VDV_mpi(
        comm,
        inp['eig_dir'],inp['conf_id'],inp['Nt'],inp['Nx'],
        inp['Nev1'],-inp['px'],-inp['py'],-inp['pz']
    )
    # vdv_src_all= comm.bcast(vdv_src_all,root=0)
    # comm.Barrier()
    vdv_snk_all = distillation.VDV_mpi(
        comm,
        inp['eig_dir'],inp['conf_id'],inp['Nt'],inp['Nx'],
        inp['Nev1'],inp['px'],inp['py'],inp['pz']
    )
    # vdv_snk_all= comm.bcast(vdv_snk_all,root=0)
    # comm.Barrier()

    #* alloc tast according to tsnk
    loc_task_list = MPI_task_distribution(inp['Nt'] ,mpisize,rank)
    len_loc       = len(loc_task_list)
    list_len_loc  = comm.gather(len_loc,root=0)
    max_loc_task  = max(list_len_loc) if root else None
    max_loc_task  = comm.bcast(max_loc_task,root=0)

    if root:
        print(general.get_func_name(),":",f"root get {len(loc_task_list)} tasks.")
    comm.Barrier()
    
    def pion_3pt_tsrc(tsrc,tseq,eig_max):

        tsnk = (tsrc + tseq)%inp['Nt']   ## here "delt" is more  appropriate
        peram_tsrc      = distillation.readin_peram_tsrc(inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],int(tsrc))   
        anti_peram_tsrc = contract("ab,tcblm,cd->tadml",gamma(15),numpy.conj(peram_tsrc),gamma(15))
        peram_tsnk      = distillation.readin_peram_tsrc(inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],int(tsnk))   
        anti_peram_tsnk = contract("ab,tcblm,cd->tadml",gamma(15),numpy.conj(peram_tsnk),gamma(15))
        # peram_curt      = contract("tsn, tabln,be,tezxs->tazlx",vzdv,peram_tsrc,gamma(8),anti_peram_tsnk)
        three           = numpy.zeros( (eig_max,inp['Nt']),dtype=complex )
        # print("huzhch,here")
        # if root:
        #     print(general.get_func_name(),f": begin loop eigens, eigen_max = {eig_max}:")
        for ie in range(eig_max):
            # ie = eig_max-1
            if root:
                print(ie)
            eig = ie + 1
            peram_curt = contract(
                "tabln,tns,be,tezsx->tazlx",
                anti_peram_tsnk[:,:,:,:eig,:eig],
                vzdv[:,:eig,:eig],
                gamma(8),
                peram_tsrc[:,:,:,:eig,:eig],
            )

            three[ie] =numpy.roll(
                contract( 
                    "ab, bcij,cd,jk,tdakl,li->t",
                    gamma(15),
                    anti_peram_tsrc[tsnk,:,:,:eig,:eig],
                    gamma(15),
                    vdv_snk_all[tsnk,:eig,:eig],
                    peram_curt[:,:,:,:eig,:eig], 
                    vdv_src_all[tsrc,:eig,:eig]
                ),shift=-tsrc,axis=0
            )
            # break
        return three


    def pion_3pt_tsrc(tsrc,tseq,loc_task_t,eig_max):
        _t0 = timer()
        three = numpy.zeros((eig_max,len(loc_task_list)),dtype=complex)
        def core_c3_pion_tsnk():
            c3 = numpy.zeros((eig_max),dtype=complex)
            _anti_peram_tsnk = contract("ab,cblm,cd->adml",gamma(15),numpy.conj(_peram_tsnk_loc),gamma(15))
            for ie in range(eig_max):
                eig = ie + 1
                _peram_curt = contract(
                    "abln,ns,be,ezsx->azlx",
                    _anti_peram_tsnk[:,:,:eig,:eig],_vzdv_cur[:eig,:eig],gamma(8),_peram_tsrc_loc[:,:,:eig,:eig],
                )
                c3[ie] = contract( 
                    "ab, bcij,cd,jk,dakl,li->",
                    gamma(15),anti_peram_tsrc_tsnk[:,:,:eig,:eig],gamma(15),_vdv_snk[:eig,:eig],_peram_curt[:,:,:eig,:eig],_vdv_src[:eig,:eig]
                )
            return c3
 
        tsnk = (tsrc + tseq)%inp['Nt']   ## here "delt" is more  appropriate
        peram_tsrc           = distillation.readin_peram_tsrc(inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],int(tsrc))    if root else None
        anti_peram_tsrc_tsnk = contract("ab,cblm,cd->adml",gamma(15),numpy.conj(peram_tsrc[tsnk]),gamma(15))          if root else None
        anti_peram_tsrc_tsnk = comm.bcast(anti_peram_tsrc_tsnk,root=0)
        peram_tsnk           = distillation.readin_peram_tsrc(inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],int(tsnk))      if root else None
        # if root:
        #     print(general.get_func_name(),f": begin loop eigens, eigen_max = {eig_max}:")

        ###loop tcurrent MPI
        it = -1         ## the loop t is time current
        while it<(max_loc_task-1):
            it=it+1
            if (it<len(loc_task_list)):
                t = loc_task_t[it]
            else:
                t =-1
            _peram_tsrc_loc = MPI_pass_numarr(comm,peram_tsrc,int(t),0)
            _peram_tsnk_loc = MPI_pass_numarr(comm,peram_tsnk,int(t),0)
            _vzdv_cur = MPI_pass_numarr(comm,vzdv,int(t),0)
            _vdv_src  = MPI_pass_numarr(comm,vdv_src_all,int(tsrc),0)
            _vdv_snk  = MPI_pass_numarr(comm,vdv_snk_all,int(tsnk),0)
            ############ Task Core ###############
            if not t==-1:
                three[:,it] = core_c3_pion_tsnk()
            ############ Task Core ###############
        comm.Barrier()
        if rank == 0:
            # print("pass data to rank 0")
            for process in range(1, mpisize):
                three   =numpy.concatenate( (three, comm.recv(source=process, tag=159)), axis=1) 
            _tf = timer()
            print(general.get_func_name(),f"Tasks done for tsrc {tsrc} with {_tf-_t0} seconds!")
            return numpy.roll(three,shift=-tsrc,axis=1)
        else:
            comm.send(three,dest=0,tag=159)
        return 0


    def pion_3pt_tlist(tlist,tseq,eig_max):
        if root:
            print(general.get_func_name(),":",f"Calculate 3pt for pion...")
        threept = numpy.zeros( (eig_max,inp['Nt']),dtype=complex ) if root else 0
        for tsrc in range(inp['Nt']):
            threept = threept + pion_3pt_tsrc(tsrc,tseq,tlist,eig_max)
            if root:
                print(general.get_func_name(),":",f"task in tsrc {tsrc} being done...")
        comm.Barrier()
        if root:
            return threept
        else:
            return 0


    for tseq in inp['tseq']:
        if root:
            print(general.get_func_name(),f": calculate 3pt in tsep={tseq}")
        threept = pion_3pt_tlist(loc_task_list,int(tseq),inp['Nev1']) 
        if root:
            print(threept[-1])
        if root:
            file_name_3pt = inp['save_folder']  + f"/Pion_3pt_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}_{inp['dir']}link{inp['Link_len']}_tseq{tseq}_eig{inp['Nev1']}.pkl"
            pickle.dump(threept,open(file_name_3pt,'wb'))
            print(general.get_func_name(),f"save twopt into [{file_name_3pt}]")
    comm.Barrier()
    if root:
        # print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
        tend = timer()
        print(general.get_func_name(),f":finished successfully with {tend-tstart} seconds!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    return 0





def dstl_pion_3pt_link_MPItsnk_fixSS(comm,*para,**k_para):
    "loop in tsnk; and we fix the number of source and sink"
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
    inp['tseq']         = list([0])
    inp['cfg_path']     = str("0")
    inp['dir']          = str("xx")
    inp['Link_len']     = int(0)
    inp['save_folder']  = str("0")

    all_para = list(para) + list(k_para.values())
    if root:
        inp = general.pass_para(inp,all_para)
    inp = comm.bcast(inp,root=0)
    
    vzdv = distillation.VDV_link_tsrc_mpi(
        comm,
        inp['eig_dir'],inp['conf_id'],inp['Nt'],inp['Nx'],
        inp['Nev1'],inp['cfg_path'],inp['dir'],inp['Link_len'] 
    )
    if root:
        print(vzdv.shape)
    # vzdv = comm.bcast(vzdv,root=0)
    comm.Barrier()

    vdv_src_all = distillation.VDV_mpi(
        comm,
        inp['eig_dir'],inp['conf_id'],inp['Nt'],inp['Nx'],
        inp['Nev1'],-inp['px'],-inp['py'],-inp['pz']
    )
    # vdv_src_all= comm.bcast(vdv_src_all,root=0)
    # comm.Barrier()
    vdv_snk_all = distillation.VDV_mpi(
        comm,
        inp['eig_dir'],inp['conf_id'],inp['Nt'],inp['Nx'],
        inp['Nev1'],inp['px'],inp['py'],inp['pz']
    )
    # vdv_snk_all= comm.bcast(vdv_snk_all,root=0)
    # comm.Barrier()

    #* alloc tast according to tsnk
    loc_task_list = MPI_task_distribution(inp['Nt'] ,mpisize,rank)
    len_loc       = len(loc_task_list)
    list_len_loc  = comm.gather(len_loc,root=0)
    max_loc_task  = max(list_len_loc) if root else None
    max_loc_task  = comm.bcast(max_loc_task,root=0)

    if root:
        print(general.get_func_name(),":",f"root get {len(loc_task_list)} tasks.")
    comm.Barrier()
    
    def pion_3pt_tsrc(tsrc,tseq,eig_max):

        tsnk = (tsrc + tseq)%inp['Nt']   ## here "delt" is more  appropriate
        peram_tsrc      = distillation.readin_peram_tsrc(inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],int(tsrc))   
        anti_peram_tsrc = contract("ab,tcblm,cd->tadml",gamma(15),numpy.conj(peram_tsrc),gamma(15))
        peram_tsnk      = distillation.readin_peram_tsrc(inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],int(tsnk))   
        anti_peram_tsnk = contract("ab,tcblm,cd->tadml",gamma(15),numpy.conj(peram_tsnk),gamma(15))
        three           = numpy.zeros( (eig_max,inp['Nt']),dtype=complex )
        for ie in range(eig_max):
            # ie = eig_max-1
            if root:
                print(ie)
            eig = ie + 1
            peram_curt = contract(
                "tabln,tns,be,tezsx->tazlx",
                anti_peram_tsnk[:,:,:,:-1,:eig],
                vzdv[:,:eig,:eig],
                gamma(8),
                peram_tsrc[:,:,:,:eig,:-1],
            )

            three[ie] =numpy.roll(
                contract( 
                    "ab, bcij,cd,jk,tdakl,li->t",
                    gamma(15),
                    anti_peram_tsrc[tsnk,:,:,:-1,:-1],
                    gamma(15),
                    vdv_snk_all[tsnk,:-1,:-1],
                    peram_curt[:,:,:,:-1,:-1], 
                    vdv_src_all[tsrc,:-1,:-1]
                ),shift=-tsrc,axis=0
            )
            # break
        return three


    def pion_3pt_tsrc(tsrc,tseq,loc_task_t,eig_max):
        _t0 = timer()
        three = numpy.zeros((eig_max,len(loc_task_list)),dtype=complex)
        def core_c3_pion_tsnk():
            c3 = numpy.zeros((eig_max),dtype=complex)
            _anti_peram_tsnk = contract("ab,cblm,cd->adml",gamma(15),numpy.conj(_peram_tsnk_loc),gamma(15))
            for ie in range(eig_max):
                eig = ie + 1
                _peram_curt = contract(
                    "abln,ns,be,ezsx->azlx",
                    _anti_peram_tsnk[:,:,:eig,:eig],_vzdv_cur[:eig,:eig],gamma(8),_peram_tsrc_loc[:,:,:eig,:eig],
                )
                c3[ie] = contract( 
                    "ab, bcij,cd,jk,dakl,li->",
                    gamma(15),anti_peram_tsrc_tsnk[:,:,:eig,:eig],gamma(15),_vdv_snk[:eig,:eig],_peram_curt[:,:,:eig,:eig],_vdv_src[:eig,:eig]
                )
            return c3
 
        tsnk = (tsrc + tseq)%inp['Nt']   ## here "delt" is more  appropriate
        peram_tsrc           = distillation.readin_peram_tsrc(inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],int(tsrc))    if root else None
        anti_peram_tsrc_tsnk = contract("ab,cblm,cd->adml",gamma(15),numpy.conj(peram_tsrc[tsnk]),gamma(15))  if root else None
        anti_peram_tsrc_tsnk = comm.bcast(anti_peram_tsrc_tsnk,root=0)
        peram_tsnk           = distillation.readin_peram_tsrc(inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],int(tsnk)) if root else None
        # if root:
        #     print(general.get_func_name(),f": begin loop eigens, eigen_max = {eig_max}:")

        ###loop tcurrent MPI
        it = -1         ## the loop t is time current
        while it<(max_loc_task-1):
            it=it+1
            if (it<len(loc_task_list)):
                t = loc_task_t[it]
            else:
                t =-1
            _peram_tsrc_loc = MPI_pass_numarr(comm,peram_tsrc,int(t),0)
            _peram_tsnk_loc = MPI_pass_numarr(comm,peram_tsnk,int(t),0)
            _vzdv_cur = MPI_pass_numarr(comm,vzdv,int(t),0)
            _vdv_src  = MPI_pass_numarr(comm,vdv_src_all,int(tsrc),0)
            _vdv_snk  = MPI_pass_numarr(comm,vdv_snk_all,int(tsnk),0)
            ############ Task Core ###############
            if not t==-1:
                three[:,it] = core_c3_pion_tsnk()
            ############ Task Core ###############
        comm.Barrier()
        if rank == 0:
            # print("pass data to rank 0")
            for process in range(1, mpisize):
                three   =numpy.concatenate( (three, comm.recv(source=process, tag=159)), axis=1) 
            _tf = timer()
            print(general.get_func_name(),f"Tasks done for tsrc {tsrc} with {_tf-_t0} seconds!")
            return numpy.roll(three,shift=-tsrc,axis=1)
        else:
            comm.send(three,dest=0,tag=159)
        return 0


    def pion_3pt_tlist(tlist,tseq,eig_max):
        if root:
            print(general.get_func_name(),":",f"Calculate 3pt for pion...")
        threept = numpy.zeros( (eig_max,inp['Nt']),dtype=complex ) if root else 0
        for tsrc in range(inp['Nt']):
            threept = threept + pion_3pt_tsrc(tsrc,tseq,tlist,eig_max)
            if root:
                print(general.get_func_name(),":",f"task in tsrc {tsrc} being done...")
        comm.Barrier()
        if root:
            return threept
        else:
            return 0


    for tseq in inp['tseq']:
        if root:
            print(general.get_func_name(),f": calculate 3pt in tsep={tseq}")
        threept = pion_3pt_tlist(loc_task_list,int(tseq),inp['Nev1']) 
        if root:
            print(threept[-1])
        if root:
            file_name_3pt = inp['save_folder']  + f"/Pion_3pt_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}_{inp['dir']}link{inp['Link_len']}_tseq{tseq}_eig{inp['Nev1']}.pkl"
            pickle.dump(threept,open(file_name_3pt,'wb'))
            print(general.get_func_name(),f"save twopt into [{file_name_3pt}]")
    comm.Barrier()
    if root:
        # print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
        tend = timer()
        print(general.get_func_name(),f":finished successfully with {tend-tstart} seconds!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    return 0
