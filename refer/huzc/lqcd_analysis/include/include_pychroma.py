def pychroma_port(comm,name_func,parameter,global_input):
###load perambulator
    # from include import distillation
    if name_func=="read_peram":
        from include.distillation.include_read_peram import read_peram 
        return read_peram(comm,parameter['file_path'])
    elif name_func=="read_peram_sun_cur":
        from distillation.include_read_peram import read_peram_sun_cur
        return read_peram_sun_cur(comm,
                    parameter['folder_path'],
                    int(parameter['cfg_list']),
                    int(parameter['Nev1']),       
                    int(parameter['Ntsc']),       
                    int(parameter['Ncurt']),
                    int(parameter['Nz']),
                    int(parameter['Nmpi'])
                )
#    
    elif name_func=="Pion":
        from distillation.include_hadron import pion
        return pion(
                    comm,
                    str(parameter['peram_dir']),
                    str(parameter['eig_dir']),
                    int( parameter['cfg_list']),
                    int( parameter['nt']),
                    int( parameter['nx']),
                    int( parameter['Nev']),
                    int( parameter['px']),
                    int( parameter['py']),
                    int( parameter['pz']),
                    str( parameter['save_folder']),
        )##hadron spectrum
    elif name_func=="Nucleon":
        from distillation.include_hadron import nucleon
        return nucleon(
                    comm,
                    str(parameter['peram_dir']),
                    str(parameter['eig_dir']),
                    int( parameter['cfg_list']),
                    int( parameter['nt']),
                    int( parameter['nx']),
                    int( parameter['Nev']),
                    int( parameter['px']),
                    int( parameter['py']),
                    int( parameter['pz']),
                    str( parameter['save_folder']),
        )##hadron spectrum

    elif name_func=="Pion_v2":
        from distillation.include_hadron import pion_v2
        return pion_v2(
                    comm,
                    global_input['peram_id'],
                    parameter['eig_path'],
                    int( parameter['cfg_list']),
                    int( parameter['nt']),
                    int( parameter['nx']),
                    int( parameter['Nev']),
                    int( parameter['px']),
                    int( parameter['py']),
                    int( parameter['pz']),
                    str( parameter['save_folder']),
        )

    elif name_func=="Nuc_v2":
        from distillation.include_hadron import nucleon_v2
        return nucleon_v2(
                    comm,
                    global_input['peram_id'],
                    parameter['eig_path'],
                    int( parameter['cfg_list']),
                    int( parameter['nt']),
                    int( parameter['nx']),
                    int( parameter['Nev']),
                    int( parameter['px']),
                    int( parameter['py']),
                    int( parameter['pz']),
                    str( parameter['save_folder']),
        )




###pdf
    elif name_func=="Nuc_3pt":
        from distillation.include_hadron import nuc_3pt
        return nuc_3pt(comm,
                    global_input['peram_id'],
                    global_input['peram_curt_id'],
                    parameter['eig_path'],
                    int( parameter['cfg_list']),
                    int( parameter['nt']),
                    int( parameter['nx']),
                    int( parameter['Nev']),
                    int( parameter['px']),
                    int( parameter['py']),
                    int( parameter['pz']),
                    str( parameter['save_folder']),
            )

    elif name_func=="Pion_3pt":
        from distillation.include_hadron import pion_3pt
        # print(global_input.keys())
        return pion_3pt(comm,
                    global_input['peram_id'],
                    global_input['peram_curt_id'],
                    parameter['eig_path'],
                    int( parameter['cfg_list']),
                    int( parameter['nt']),
                    int( parameter['nx']),
                    int( parameter['Nev']),
                    int( parameter['px']),
                    int( parameter['py']),
                    int( parameter['pz']),
                    str( parameter['save_folder']),
                )

    elif name_func=="dstl_pion_3pt":
        from distillation.include_QuasiPdf import dstl_pion_3pt
        # print(global_input.keys())
        return dstl_pion_3pt(comm,
                    str(parameter['peram_dir']),
                    str(parameter['eig_dir']),
                    int( parameter['cfg_list']),
                    int( parameter['nt']),
                    int( parameter['nx']),
                    int( parameter['Nev']),
                    int( parameter['px']),
                    int( parameter['py']),
                    int( parameter['pz']),
                    list( parameter['tseq']),
                    str( parameter['save_folder']),
                )
    elif name_func=="dstl_pion_3pt_v2":
        from distillation.include_QuasiPdf import dstl_pion_3pt_v2
        return dstl_pion_3pt_v2(comm,
                    str(parameter['peram_dir']),
                    str(parameter['eig_dir']),
                    int( parameter['cfg_list']),
                    int( parameter['nt']),
                    int( parameter['nx']),
                    int( parameter['Nev']),
                    int( parameter['px']),
                    int( parameter['py']),
                    int( parameter['pz']),
                    list( parameter['tseq'].split()),
                    str( parameter['save_folder']),
                )
    elif name_func=="dstl_pion_3pt_link":
        from include.distillation.include_QuasiPdf import dstl_pion_3pt_link
        from include.distillation.include_QuasiPdf import dstl_pion_3pt_link_MPItsnk
        if isinstance(parameter['tseq'],str):
            tsep_list = parameter['tseq'].split()
        elif  isinstance(parameter['tseq'],list):
            tsep_list = parameter['tseq']
        else:
            raise TypeError

        return dstl_pion_3pt_link_MPItsnk(comm,
                    str(parameter['peram_dir']),
                    str(parameter['eig_dir']),
                    int( parameter['cfg_list']),
                    int( parameter['nt']),
                    int( parameter['nx']),
                    int( parameter['Nev']),
                    int( parameter['px']),
                    int( parameter['py']),
                    int( parameter['pz']),
                    tsep_list,
                    str( parameter['cfg_path']),
                    str(parameter['dir']),
                    int(parameter['Link_len']),
                    str( parameter['save_folder']),
                )

    elif name_func=="dstl_pion_3pt_link_fixSS":
        # from include.distillation.include_QuasiPdf import dstl_pion_3pt_link
        from . import distillation as dist
        if isinstance(parameter['tseq'],str):
            tsep_list = parameter['tseq'].split()
        elif  isinstance(parameter['tseq'],list):
            tsep_list = parameter['tseq']
        else:
            raise TypeError

        return dist.dstl_pion_3pt_link_MPItsnk_fixSS(comm,
                    str(parameter['peram_dir']),
                    str(parameter['eig_dir']),
                    int( parameter['cfg_list']),
                    int( parameter['nt']),
                    int( parameter['nx']),
                    int( parameter['Nev']),
                    int( parameter['px']),
                    int( parameter['py']),
                    int( parameter['pz']),
                    tsep_list,
                    str( parameter['cfg_path']),
                    str(parameter['dir']),
                    int(parameter['Link_len']),
                    str( parameter['save_folder']),
                )



    elif name_func=="dstl_QuasiPDF_2pt_pion_mpiTsk":
        from . import distillation as dist
        # from include.distillation.include_QuasiPdf import dstl_QuasiPDF_2pt_pion_mpiTsk

        return dist.dstl_QuasiPDF_2pt_pion_mpiTsk(comm,
                    str(parameter['peram_dir']),
                    str(parameter['eig_dir']),
                    int( parameter['cfg_list']),
                    int( parameter['nt']),
                    int( parameter['nx']),
                    int( parameter['Nev']),
                    int( parameter['px']),
                    int( parameter['py']),
                    int( parameter['pz']),
                    str( parameter['save_folder']),
                )

    # elif name_func=="Qusi-PDF":
    #     from distillation.include_QuasiPdf import Threept
    #     return Threept(
    #                 comm,
    #                 str(parameter['peram_dir']),
    #                 str(parameter['eig_dir']),
    #                 int( parameter['cfg_list']),
    #                 int( parameter['nt']),
    #                 int( parameter['nx']),
    #                 int( parameter['Nev']),
    #                 int( parameter['px']),
    #                 int( parameter['py']),
    #                 int( parameter['pz']),
    #                 int( parameter['tseq']),
    #                 str( parameter['save_folder']),
    #     )##hadron spectrum


    else:
        print(f"there is no '{name_func}' function")
        raise ValueError
        
