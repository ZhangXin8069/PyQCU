import include.include_general as general
from include.MPI.include_MPI_tool import  MPI_task_distribution,MPI_pass_numarr,MPI_get_eqv_task
import numpy as np,numpy
import include.distillation.include_distillation as distillation
from opt_einsum import contract
from time import time as timer
from include.include_phys import gamma
import pickle

def pion(comm,*para,**k_para):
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
            peram_tsrc = distillation .readin_peram_tsrc(
                inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],
                int(tsrc)
            )   # t_source , t_sink, d_sink, d_source, ev_sink, ev_source,  complex
            # if root:
                # print(peram_tsrc.shape)
            # vdv_src = dist.VDV_assemble(
            #     inp['eig_dir'],tsrc,inp['Nev1'],
            #     inp['conf_id'],inp['Nx'],
            #     inp['px'],inp['py'],inp['pz']
            # ) 

            # vdv_sink = numpy.zeros_like(vsv_src)
            ################### excute contraction #######################
            # m = contract( "bayx,yz,bazq,qx->",numpy.conj(peram_tsrc[0,tsk,:,:,:,:]),vdv_sink[:,:],peram_tsrc[0,tsk,:,:,:,:], vdv_src[:,:]   ) 
            twopt = twopt+numpy.roll( 
                contract( "tbayx,tyz,tbazq,qx->t",
                numpy.conj(peram_tsrc[0,:,:,:,:,:]),
                numpy.conj(vdv_allt[:,:,:]),
                peram_tsrc[0,:,:,:,:,:], 
                vdv_allt[tsrc,:,:]
                ), shift=-tsrc,axis=0
            )
            ###################  done contraction  #######################
            # twopt[(tsk-tsrc)%inp['Nt']] =  twopt[(tsk-tsrc)%inp['Nt']] + m
        if root:
            print(general.get_func_name(),"All tasks done in root!")
        return twopt

    twopt = pion_tsrc(loc_task_list)
    if rank == 0:
        for process in range(1, mpisize):
            if (loc_task_list[0] != 'none'):
                twopt = twopt + comm.recv(source=process, tag=19)
        # print(general.get_func_name(),": run successfully!")

        file_name = inp['save_folder']  + f"/Pion_2pt_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}.pickle"
        pickle.dump(twopt,open(file_name,'wb'))
        print(twopt)

        print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
        return twopt
    else:
        comm.send(twopt,dest=0,tag=19)
        return 0
##---------------------------------------------------------------------------------------
##---------------------------------------------------------------------------------------
def pion_v2(comm,*para,**k_para):
    import include.distillation.include_distillation as distillation
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    root = (rank==0)
    if root:
        print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    ##### parameter#####
    inp = {}
    inp['peram']        = numpy.zeros(1) if root else None
    # inp['peram_dir']    = numpy
    inp['eig_dir']      = str("0")
    inp['conf_id']      = int("0")
    inp['Nt']           = int(0)
    inp['Nx']           = int(0)
    inp['Nev1']         = int(0)
    inp['px']           = int(0)
    inp['py']           = int(0)
    inp['pz']           = int(0)
    inp['save_folder']  = str('0')
    all_para = list(para) + list(k_para.values())
    if root:
        inp = general.pass_para(inp,all_para)
    peram_all      = inp['peram']                if root else None    #(25, 72, 11, 4, 4, 100, 100)
    del inp['peram']     
    inp = comm.bcast(inp,root=0)
    ##### parameter#####

    vdv_allt = distillation.VDV_mpi_v2(comm,
        inp['eig_dir'],
        int(inp['conf_id']),
        inp['Nt'],
        inp['Nx'],
        inp['Nev1'],
        inp['px'],inp['py'],inp['pz']
    ) 
    vdv_allt = comm.bcast(vdv_allt,root=0)
    # peram_all = np.load(f"{inp['peram_dir']}/{inp['conf_id']}.peram.light.npy") if root else None


    if root:
        print(peram_all.shape)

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
            peram_tsrc = MPI_pass_numarr(comm,peram_all,int(tsrc),0 )
            vdv_sink   = np.roll(vdv_allt, shift=-tsrc,axis=0)
            twopt      = twopt+\
                            contract( "tbayx,tyz,tbazq,qx->t",
                                numpy.conj(peram_tsrc[:,:,:,:,:]),
                                numpy.conj(vdv_sink[:,:,:]),
                                peram_tsrc[:,:,:,:,:], 
                                vdv_allt[tsrc,:,:]
                            )/inp['Nt']
            ###################  done contraction  #######################
        if root:
            print(general.get_func_name(),"All tasks done in root!")
        return twopt

    twopt = pion_tsrc(loc_task_list)
    if rank == 0:
        for process in range(1, mpisize):
            # if (loc_task_list[0] != 'none'):
            twopt = twopt + comm.recv(source=process, tag=19)
        file_name = inp['save_folder']  + f"/Pion_2pt_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}.pickle"
        pickle.dump(twopt,open(file_name,'wb'))
        print(general.get_func_name(),f"save two point function to [{file_name}].")
        # print(general.get_func_name(),": run successfully!")
        print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
        return twopt
    else:
        comm.send(twopt,dest=0,tag=19)
        return 0
##---------------------------------------------------------------------------------------
##---------------------------------------------------------------------------------------

def nucleon(comm,*para,**k_para):
    import include.distillation.include_distillation as distillation
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    root = (rank==0)
    if root:
        print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    ##### parameter#####
    inp = {}
    inp['peram_dir']    = str("0")
    inp['vvv_dir']      = str("0")
    inp['conf_id']      = int("0")
    inp['Nt']           = int(0)
    inp['Nx']           = int(0)
    inp['Nev1']         = int(0)
    inp['px']           = int(0)
    inp['py']           = int(0)
    inp['pz']           = int(0)
    inp['save_folder']  = str('0')
    all_para = list(para) + list(k_para.values())
    if root:
        inp = general.pass_para(inp,all_para)
    inp = comm.bcast(inp,root=0)

    # vvv_allt = distillation.readin_VVV_mpi(
    #    comm,
    #    inp['vvv_dir'],inp['conf_id'],inp['Nt'],inp['Nx'],
    #    inp['Nev1'],inp['px'],inp['py'],inp['pz']
    # )
    vvv_allt = distillation.vvv_mpi(
       comm,
       inp['vvv_dir'],inp['conf_id'],inp['Nt'],inp['Nx'],
       inp['Nev1'],inp['px'],inp['py'],inp['pz']
    )
    t000 = timer()
    vvv_allt = comm.bcast(vvv_allt,root=0) 
    tfff = timer()
    if root:
        print(general.get_func_name(),f":pass vvv use time {tfff-t000}")
        # print(vvv_allt.shape)

    matrix_pplus =  0.5 * (gamma(0) + gamma(8))  # positive parity projection
    matrix_pminus = 0.5 * (gamma(0) - gamma(8))  # negative parity projection
    loc_task_list = MPI_task_distribution(inp['Nt'] ,mpisize,rank)
    if root:
        print(general.get_func_name(),":",f"root get {len(loc_task_list)} tasks.")
       
    def nucleon_tsrc(t_list):
        twopt    = numpy.zeros((inp['Nt']),dtype=complex)
        contrac_nucl_matrix = numpy.zeros((inp['Nt'],4,4),dtype=complex)
        it=-1
        tnuc0 = timer()
        for tsrc in t_list:
            it = it +1
            if root:
                print(general.get_func_name(),":",f"task {it} being done...")
            peram_tsrc = distillation.readin_peram_tsrc(
                inp['peram_dir'],int(inp['conf_id']),inp['Nt'],inp['Nev1'],
                int(tsrc)
            )   # t_source , t_sink, d_sink, d_source, ev_sink, ev_source,  complex
            tnuc1= timer()
            for tsk in range(inp['Nt']):
            # for tsk in [(tsrc-1)%96,tsrc,(tsrc+1)%96]:
                time_tsk = timer()
                contrac_nucl_matrix[tsk] = contract(
                        "zt,ys,abc,tsae,xybf,zrcg,efg->xr",
                        -gamma(5),-gamma(5),
                        vvv_allt[tsk,:,:,:],
                        peram_tsrc[0,tsk,:,:,:,:],
                        peram_tsrc[0,tsk,:,:,:,:],
                        peram_tsrc[0,tsk,:,:,:,:],
                        numpy.conj(vvv_allt[tsrc,:,:,:]),
                    ) - contract(
                        "zt,ys,abc,tsae,xrbg,zycf,efg->xr",
                        -gamma(5),-gamma(5),
                        vvv_allt[tsk,:,:,:],
                        peram_tsrc[0,tsk,:,:,:,:],
                        peram_tsrc[0,tsk,:,:,:,:],
                        peram_tsrc[0,tsk,:,:,:,:],
                        numpy.conj(vvv_allt[tsrc,:,:,:]),
                    )

                anti_sys = -1 if tsk<tsrc else 1
                tpp = (tsk-tsrc)%inp['Nt']
                twopt[tpp] = twopt[tpp] + anti_sys * contract("xr,rx->", matrix_pplus, contrac_nucl_matrix[tsk])
                if root:
                    print("check:",tpp,twopt[tpp])
                anti_sys = -1 if tsk>tsrc else 1
                tpm = (inp['Nt']-(tsk-tsrc)%inp['Nt'])%inp['Nt']
                twopt[tpm] = twopt[tpm] + anti_sys * contract("xr,rx->", matrix_pminus, contrac_nucl_matrix[tsk])
                if root:
                    print(general.get_func_name(),":tsk-",tsk," done with",timer()-time_tsk,'sec.')
            tnuc2=timer()
            if root:
                print(general.get_func_name(),":tsrc-",tsrc," done!",'used time',tnuc2-tnuc1,'s.',(tnuc2-tnuc1)/inp['Nt'], "seconds per once.")
        tnucf = timer()
        if root:
            print(general.get_func_name(),": constraction use",tnucf-tnuc0,"seconds totally.",(tnucf-tnuc0)/len(t_list)/inp['Nt'], "seconds per once." )
            ###################  done contraction  #######################
        if root:
            print(general.get_func_name(),"All tasks done in root!")
        return twopt

    twopt = nucleon_tsrc(loc_task_list)
    if rank == 0:
        for process in range(1, mpisize):
            if (loc_task_list[0] != 'none'):
                twopt = twopt + comm.recv(source=process, tag=19)
        # print(general.get_func_name(),": run successfully!")

        file_name = inp['save_folder']  + f"/Nuc_2pt_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}.pickle"
        pickle.dump(twopt,open(file_name,'wb'))

        print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<","\n")
        return twopt
    else:
        comm.send(twopt,dest=0,tag=19)
        return 0


##---------------------------------------------------------------------------------------

def nucleon_v2(comm,*para,**k_para):
    import include.distillation.include_distillation as distillation
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    root = (rank==0)
    if root:
        print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")

    ##### parameter#####
    inp = {}
    inp['peram']        = numpy.zeros(1) if root else None
    inp['eig_dir']      = str("0")
    inp['conf_id']      = int("0")
    inp['Nt']           = int(0)
    inp['Nx']           = int(0)
    inp['Nev1']         = int(0)
    inp['px']           = int(0)
    inp['py']           = int(0)
    inp['pz']           = int(0)
    inp['save_folder']  = str('0')
    all_para = list(para) + list(k_para.values())
    if root:
        inp = general.pass_para(inp,all_para)
    peram_all      = inp['peram']                if root else None    #(25, 72, 11, 4, 4, 100, 100)
    del inp['peram']     
    inp = comm.bcast(inp,root=0)
    ##### parameter#####

    vvv_allt = distillation.vvv_mpi_v2(
       comm,
       inp['eig_dir'], 
       inp['conf_id'], 
       inp['Nt'], 
       inp['Nx'],
       inp['Nev1'],
       inp['px'],
       inp['py'],
       inp['pz']
    )
    
    # pickle.dump(vvv_allt,open("./vvv.pickle","wb"))
    # vvv_allt = pickle.load(open("./vvv.pickle","rb")) if root else None
    # peram_all = np.load(f"{inp['peram_dir']}/{inp['conf_id']}.peram.light.npy") if root else None
    if root:
        print(general.get_func_name(),":load perambulator with shape ",peram_all.shape)
    comm.Barrier()

    matrix_pplus =  0.5 * (gamma(0) + gamma(8))  # positive parity projection
    matrix_pminus = 0.5 * (gamma(0) - gamma(8))  # negative parity projection
    loc_task_list = MPI_task_distribution(inp['Nt'] ,mpisize,rank)
    if root:
        print(general.get_func_name(),":",f"root get {len(loc_task_list)} tasks.")
       

    def nucleon_tsrc(t_list):
        twopt_pp    = numpy.zeros((len(t_list),inp['Nt']),dtype=complex)
        twopt_pm    = numpy.zeros((len(t_list),inp['Nt']),dtype=complex)
        contrac_nucl_matrix = numpy.zeros((inp['Nt'],4,4),dtype=complex)
        it=-1
        tnuc0 = timer()
        for tsrc in t_list:
            tnuc1= timer()
            it = it +1
            if root:
                print("\n",general.get_func_name(),":",f"task {it} being done...\n")

            peram_tsrc = np.roll( MPI_pass_numarr(comm,peram_all,int(tsrc),int(0)), shift=tsrc, axis=int(0)   )
            # peram_tsrc = MPI_pass_numarr( comm, peram_all, int(tsrc), int(0) )

            vvv_src = MPI_pass_numarr(comm,vvv_allt,int(tsrc),0)
            # for dt in range(inp['Nt']):
            if root:
                print(general.get_func_name(),"begin t sink loop:")
            for tsk in range(inp['Nt']):
                time_tsk = timer()
                vvv_snk = MPI_pass_numarr(comm,vvv_allt,tsk,0)
                contrac_nucl_matrix[tsk] = contract(
                        "zt,ys,abc,tsae,xybf,zrcg,efg->xr",
                        -gamma(5),-gamma(5),
                        vvv_snk[:,:,:],
                        peram_tsrc[tsk,:,:,:,:],
                        peram_tsrc[tsk,:,:,:,:],
                        peram_tsrc[tsk,:,:,:,:],
                        numpy.conj(vvv_src[:,:,:]),
                    ) - contract(
                        "zt,ys,abc,tsae,xrbg,zycf,efg->xr",
                        -gamma(5),-gamma(5),
                        vvv_snk[:,:,:],
                        peram_tsrc[tsk,:,:,:,:],
                        peram_tsrc[tsk,:,:,:,:],
                        peram_tsrc[tsk,:,:,:,:],
                        numpy.conj(vvv_src[:,:,:]),
                    )

                anti_sys = -1 if tsk<tsrc else 1
                tpp = (tsk-tsrc)%inp['Nt']
                twopt_pp[it,tpp] =  anti_sys * contract("xr,rx->", matrix_pplus, contrac_nucl_matrix[tsk])

                anti_sys = -1 if tsk>tsrc else 1
                tpm = (inp['Nt']-(tsk-tsrc)%inp['Nt'])%inp['Nt']
                twopt_pm[it,tpm] = anti_sys * contract("xr,rx->", matrix_pminus, contrac_nucl_matrix[tsk])


                if root:
                    # print("check: two_pm,",tpp,twopt_pm[it])
                    print(general.get_func_name(),":tsk-",tsk," done with",timer()-time_tsk,'sec.')
                ################
                # tpp = tsk
                # anti_sys = -1 if ((tsk+tsrc)>inp['Nt']) else 1
                # twopt[tpp] = twopt[tsk] + anti_sys * contract("xr,rx->", matrix_pplus, contrac_nucl_matrix[tsk])/inp['Nt']
                # if root:
                #     print("check:",tpp,twopt[tpp])

                # anti_sys = -1 if  ((tsk+tsrc)<inp['Nt']) else 1
                # tpm = ( inp['Nt']-tsk ) % inp['Nt']
                # twopt[tpm] = twopt[tpm] + anti_sys * contract("xr,rx->", matrix_pminus, contrac_nucl_matrix[tsk])/inp['Nt']

                # if root:
                #     print(general.get_func_name(),":tsk-",tsk," done with",timer()-time_tsk,'sec.')
            tnuc2=timer()
            if root:
                print(general.get_func_name(),":tsrc-",tsrc," done!",'used time',tnuc2-tnuc1,'s.')
        tnucf = timer()
        if root:
            print(general.get_func_name(),": constraction use",tnucf-tnuc0,"seconds totally.")
            ###################  done contraction  #######################
        if root:
            print(general.get_func_name(),"All tasks done in root!")
        # return twopt
        return twopt_pp,twopt_pm

    twopt_pp,twopt_pm = nucleon_tsrc(loc_task_list)
    twopt = (twopt_pp + twopt_pm)/2
    comm.Barrier()
    if rank == 0:
        for process in range(1, mpisize):
            # if (loc_task_list[0] != 'none'):
            # twopt = twopt + comm.recv(source=process, tag=19)
            twopt = numpy.concatenate( (twopt, comm.recv(source=process, tag=19)),axis=0)
            # twopt_pp = numpy.concatenate( (twopt_pp , comm.recv(source=process, tag=19)),axis=0)
            # twopt_pm = numpy.concatenate( (twopt_pm , comm.recv(source=process, tag=20)),axis=0)
            print(general.get_func_name(), f": receive data from {process}.")
        bar_twopt = numpy.mean(twopt,axis=0)

        # print(general.get_func_name(),"the pp result is:\n",twopt_pp)
        # print(general.get_func_name(),"the pm result is:\n",twopt_pm)
        # pickle.dump(twopt_pp,open("./two_pp.pickle","wb"))
        # pickle.dump(twopt_pm,open("./two_pm.pickle","wb"))
        file_name = inp['save_folder']  + f"/Nuc_2pt_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}.pickle"
        pickle.dump( bar_twopt, open(file_name,'wb') )
        print(bar_twopt)
        print(general.get_func_name(), f"save nucleon 2 point function in [{file_name}]")

        print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n")
        return 0
    else:
        comm.send(twopt,dest=0,tag=19)
        # comm.send(twopt_pp,dest=0,tag=19)
        # comm.send(twopt_pm,dest=0,tag=20)
        return 0

#---------------------------------------------------------------------------------------
def pion_3pt(comm,*para,**k_para):
    import include.distillation.include_distillation as distillation
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    root = (rank==0)
    if root:
        print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    ##### parameter#####
    inp = {}
    inp['peram']        = numpy.zeros(1) if root else None
    inp['peram_curt']   = numpy.zeros(1) if root else None
    inp['eig_dir']      = str("0")
    inp['conf_id']      = int("0")
    inp['Nt']           = int(0)
    inp['Nx']           = int(0)
    inp['Nev1']         = int(0)
    inp['px']           = int(0)
    inp['py']           = int(0)
    inp['pz']           = int(0)
    inp['save_folder']  = str('0')
    all_para = list(para) + list(k_para.values())
    if root:
        inp = general.pass_para(inp,all_para)
    # peram_curt_all = inp['peram_curt']           if root else None    #(25, 72, 11, 4, 4, 100, 100)
    peram_all      = inp['peram']                if root else None    #(25, 72, 11, 4, 4, 100, 100)
    peram_curt_all = inp['peram_curt']           if root else None    #(25, 72, 11, 4, 4, 100, 100)
    # if root:
    #     print(peram_curt_all)
    del inp['peram']     
    del inp['peram_curt']     
    inp = comm.bcast(inp,root=0)

    
    # if root:
    #     print(general.get_func_name(),f":load the peram file [{inp['peram_dir']}]")
    # peram_all      = np.load(inp['peram_dir'])   if root else None
    len_link = peram_curt_all.shape[0] if root else None
    len_link = comm.bcast(len_link,root=0)
    len_tsep = peram_curt_all.shape[2] if root else None
    len_tsep = comm.bcast(len_tsep,root=0)
    if root:
        print(general.get_func_name(),"::peram_all with shape:",peram_all.shape)
        print(general.get_func_name(),"peram_curt_all with shape:",peram_curt_all.shape)
    comm.Barrier()

    ntrc = None
    if root:
        t_peram_curt = peram_curt_all.shape[1]
        t_peram      = peram_all.shape[0]
        ntrc         = t_peram_curt   if (t_peram_curt<t_peram) else t_peram
    ntsc = comm.bcast(ntrc, root =0)
    ntsk = None
    if root:
        t_peram_curt = peram_curt_all.shape[2]
        t_peram      = peram_all.shape[1]
        ntsk         = t_peram_curt   if (t_peram_curt<t_peram) else t_peram
    ntsk = comm.bcast(ntsk, root =0)
    if root:
        print(general.get_func_name(), f":nt_src={ntsc}, nt_snk={ntsk}...")
        print(general.get_func_name(), f":mpi alloc task according t_src...")

    ##calcalate vdv
    if root:
        print(general.get_func_name(), ":calculate vdv...")
    vdv_allt = distillation.VDV_mpi_v2(comm,
        inp['eig_dir'],
        int(inp['conf_id']),
        inp['Nt'],
        inp['Nx'],
        inp['Nev1'],
        inp['px'],inp['py'],inp['pz']
    ) 
    vdv_allt = comm.bcast(vdv_allt,root=0)
    loc_task_list,task_num_loc = MPI_get_eqv_task(comm,ntsc,mpisize)    

    if root:
        print(general.get_func_name(),":",f"root get {len(loc_task_list)} tasks.")
    threept = numpy.zeros((len_link,len_tsep)) #(25,11)

    def pion_3pt_tsrc(t_list):
        twopt    = numpy.zeros( (task_num_loc,len_link,len_tsep),dtype=complex)
        it=-1
        for tsrc in t_list:
            it=it+1
            peram_tsrc              = MPI_pass_numarr(comm,peram_all,     int(tsrc),0)
            peram_curt_tsrc_alllink = MPI_pass_numarr(comm,peram_curt_all,int(tsrc),1)
            vdv_sink   = np.roll(vdv_allt, shift=-tsrc,axis=0)
            if not tsrc == -1:
                if root:
                    print(general.get_func_name(),":",f"task {it} being done...")
        ##################  calcalate core  #######################
                twopt[it] = contract(
                                "bayx,yz,ltbazq,qx->lt",
                                numpy.conj(peram_tsrc[ntsk-1,:,:,:,:]),
                                numpy.conj(vdv_sink[ ntsk-1,:,:]),
                                peram_curt_tsrc_alllink[:,:,:,:,:,:], 
                                vdv_allt[tsrc,:,:]
                            )
        ##################  calcalate core  #######################
        if root:
            print(general.get_func_name(),"All tasks done in root!")
        return twopt

    threept = pion_3pt_tsrc(loc_task_list)
    comm.Barrier()
    if rank == 0:
        for process in range(1, mpisize):
                # threept = threept + comm.recv(source=process, tag=19)
            threept =  np.concatenate( ( threept, comm.recv(source=process, tag=19)), axis=0 )
        print(threept.shape)
        bar_threept = np.mean(threept,axis=0)

        file_name = inp['save_folder']  + f"/Pion_3pt_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}.pickle"
        pickle.dump(bar_threept,open(file_name,'wb'))

        print(general.get_func_name(), f"save three piont function to [{file_name}]")
        print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n")
        return threept
    else:
        comm.send(threept,dest=0,tag=19)
        return None

#---------------------------------------------------------------------------------------
def nuc_3pt(comm,*para,**k_para):
    import include.distillation.include_distillation as distillation
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    root = (rank==0)
    if root:
        print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    ##### parameter#####
    inp = {}
    inp['peram']        = numpy.zeros(1) if root else None
    inp['peram_curt']   = numpy.zeros(1) if root else None
    inp['eig_dir']      = str("0")
    inp['conf_id']      = int("0")
    inp['Nt']           = int(0)
    inp['Nx']           = int(0)
    inp['Nev1']         = int(0)
    inp['px']           = int(0)
    inp['py']           = int(0)
    inp['pz']           = int(0)
    inp['save_folder']  = str('0')
    all_para = list(para) + list(k_para.values())

    if root:
        inp = general.pass_para(inp,all_para)
    peram      = inp['peram']                if root else None    #(25, 72, 11, 4, 4, 100, 100)
    peram_curt = inp['peram_curt']           if root else None    #(25, 72, 11, 4, 4, 100, 100)
    del inp['peram']     
    del inp['peram_curt']     

    inp = comm.bcast(inp,root=0)
    len_link = peram_curt.shape[0] if root else None
    len_link = comm.bcast(len_link,root=0)
    len_tsep = peram_curt.shape[2] if root else None
    len_tsep = comm.bcast(len_tsep,root=0)

    matrix_pplus =  0.5 * (gamma(0) + gamma(8))  # positive parity projection
    matrix_pminus = 0.5 * (gamma(0) - gamma(8))  # negative parity projection

    if root:
        print(general.get_func_name(),"::peram with shape:",peram.shape)
        print(general.get_func_name(),"peram_curt with shape:",peram_curt.shape)
    comm.Barrier()

    ntrc = 0
    if root:
        t_peram_curt = peram_curt.shape[1]
        t_peram      = peram.shape[0]
        ntrc         = t_peram_curt   if (t_peram_curt<t_peram) else t_peram
    ntsc = comm.bcast(ntrc, root =0)
    ntsk = 0
    if root:
        t_peram_curt = peram_curt.shape[2]
        t_peram      = peram.shape[1]
        ntsk         = t_peram_curt   if (t_peram_curt<t_peram) else t_peram
    ntsk = comm.bcast(ntsk, root =0)
    if root:
        print(general.get_func_name(), f":nt_src={ntsc}, nt_snk={ntsk}...")
        print(general.get_func_name(), f":mpi alloc task according t_src...")

    loc_task_list,task_num_loc = MPI_get_eqv_task(comm,ntsc,mpisize)    

    # for i in range(mpisize):
    #     if rank==i:
    #         print(rank,':',loc_task_list)
    #         print(rank,':',task_num_loc)
    #     comm.Barrier()
    if root:
        print(general.get_func_name(), f"calculate vvv...")
    vvv_allt = distillation.vvv_mpi_v2(
       comm,
       inp['eig_dir'],
       inp['conf_id'],inp['Nt'],inp['Nx'],
       inp['Nev1'],
       inp['px'],inp['py'],inp['pz']
    )

    if root:
        print( general.get_func_name(),":",f"root get {len(loc_task_list)} tasks.")
    threept = numpy.zeros((len_link,len_tsep))          #(25,11)

    def nuc_3pt_tsrc(t_list):
        twopt = numpy.ones( (task_num_loc,len_link,len_tsep), dtype=complex)
        it=-1
        tnuc1= timer()
        for tsrc in t_list:
            it=it+1
            tsk =   (ntsk-1+tsrc)%inp['Nt']
            if tsrc==0:
                print(general.get_func_name(),f": t_sink = {tsk}")
            peram_tsrc              = MPI_pass_numarr(comm,peram,     int(tsrc),0)
            # if tsrc==0:
                # print(general.get_func_name(),":check peram",peram_tsrc)
            peram_curt_tsrc_alllink = MPI_pass_numarr(comm,peram_curt,int(tsrc),1)
            # if tsrc==0:
            #     print(general.get_func_name(),":check peram_curt",peram_curt_tsrc_alllink)
            vvv_src                 = MPI_pass_numarr(comm,vvv_allt,  int(tsrc),0)
            vvv_snk                 = MPI_pass_numarr(comm,vvv_allt,  int(tsk), 0)
            if root:
                print(general.get_func_name(),":",f"task {it} being done...")
            # for tsk in range(ntsk):
            if not (tsrc==-1):
            ###################  contraction core  #######################
                contrac_nucl_matrix = contract(
                        "zt,ys,abc,lutsae,xybf,zrcg,efg->luxr",
                        -gamma(5),-gamma(5),
                        vvv_snk[:,:,:],
                        peram_curt_tsrc_alllink[:,:,:,:,:,:],
                        peram_tsrc[ntsk-1,:,:,:,:],
                        peram_tsrc[ntsk-1,:,:,:,:],
                        numpy.conj(vvv_src[:,:,:]),
                    ) - contract(
                        "zt,ys,abc,lutsae,xrbg,zycf,efg->luxr",
                        -gamma(5),-gamma(5),
                        vvv_snk[:,:,:],
                        peram_curt_tsrc_alllink[:,:,:,:,:,:],
                        peram_tsrc[ntsk-1,:,:,:,:],
                        peram_tsrc[ntsk-1,:,:,:,:],
                        numpy.conj(vvv_src[:,:,:]),
                    )
                # print(contrac_nucl_matrix.shape)
                # anti_sys = -1 if (tsk<tsrc) else 1
                anti_sys = 1 if (tsrc<=tsk) else -1
                # twopt = twopt + anti_sys * contract("xr,lurx->lu", matrix_pplus, contrac_nucl_matrix)
                twopt[it] =  anti_sys * contract("xr,lurx->lu", matrix_pplus, contrac_nucl_matrix)
                # twopt[it] = contract("xr,lurx->lu", matrix_pplus, contrac_nucl_matrix)
                # if tsrc ==0:
                #     print(tsrc,":",twopt[0])
            ###################  contraction core  #######################

                # anti_sys = -1 if tsk>tsrc else 1
                # tpm = (inp['Nt']-(tsk-tsrc)%inp['Nt'])%inp['Nt']
                # twopt[tpm] = twopt[tpm] + anti_sys * contract("xr,rx->", matrix_pminus, contrac_nucl_matrix[tsk])
                # if root:
                    # print(general.get_func_name(),":tsk-",tsk," done with",timer()-time_tsk,'sec.')
        tnuc2=timer()
        # if root:
            # print(general.get_func_name(),":tsrc-",tsrc," done!",'used time',tnuc2-tnuc1,'s.',(tnuc2-tnuc1)/inp['Nt'], "seconds per once.")
        if root:
            print(general.get_func_name(),"All tasks done in root!")
        return twopt

    threept = nuc_3pt_tsrc(loc_task_list)
    comm.Barrier()
    if rank == 0:
        for process in range(1, mpisize):
                # threept = threept + comm.recv(source=process, tag=19)
            threept =  np.concatenate( ( threept, comm.recv(source=process, tag=19)),axis=0 )
            print(general.get_func_name(), f": receive data from process: {process}.")
        file_name = inp['save_folder']  + f"/Nucleon_3pt_cfg{inp['conf_id']}_P{inp['px']}{inp['py']}{inp['pz']}.pickle"
        pickle.dump( numpy.mean(threept,axis = 0), open(file_name,'wb'))
        print(numpy.mean(threept,axis = 0))
        print(general.get_func_name(),f"save 3pt to [{file_name}]")
        print(general.get_func_name(),":finished successfully!","\n","<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<\n")
        return 0
    else:
        comm.send(threept,dest=0,tag=19)
        return 0
