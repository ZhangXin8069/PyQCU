import numpy
import os
import sys  
import include.include_general as general
import include.clover.include_information_clover as info_clover



def main():


    xml_path = sys.argv[1]
    cfg_list = int(sys.argv[2])
    ##################################  
    ini_file = open(xml_path,'w')
    ens = 1
    # cfg_list = 9900

    clover_info = info_clover.Information_clover()
    cfg_name = clover_info.setup["cfg_name"][ens]
    cfg_bfn  = clover_info.setup["cfg_bfn_arr"][ens]
    nt       = clover_info.setup["nt"][ens]
    nx       = clover_info.setup["nx"][ens]
    Nev = 100
    Nz =25
    Ncurt = 11
    Ntsc=62

    print(cfg_name,cfg_bfn)

    output_link = "./output/out_test_8.3/"
    print(f" output_link is [{output_link}]")
    peram_link  = "./input/peram_sun/" #beta6.20_mu-0.2770_ms-0.2400_L24x72/light/9900.peram.light.npy
    print(f" peram_link is [{peram_link}]")
    peram_curt_link = "./input/peram_curt_8.3/" 
    print(f" peram_curt_link is [{peram_curt_link}]")
    eig_dir_link = "./input/eigen_sun/" 
    print(f" peram_curt_link is [{eig_dir_link}]")





    print(f"""\
<?xml version="1.0" encoding="UTF-8"?>
""",file=ini_file)

    print(f"""\
    <ele>
        <measurement>
""",file=ini_file)

###############mearment##########################

    peram_path = peram_link+"/"+cfg_name +"/light/"+str(cfg_list)+".peram.light.npy"
    peram_id = "peram_normal"
    if os.path.exists(peram_path):
        read_peram(ini_file,cfg_list,peram_path,peram_id)
    else:
        print("error. [{peram_path}] didn't exist.")

    peram_curt_path = peram_curt_link+"/"+cfg_name+"/"
    peram_curt_id = "peram_curt"
    read_peram_sun_cur(ini_file, peram_curt_path,cfg_list,Nev,Ntsc,Ncurt,Nz,peram_curt_id)

    eig_path = eig_dir_link + "/" + cfg_name+ "/"

    save_folder_2pt = general.mk_outpath(output_link,cfg_bfn,"Pion_2pt",str(cfg_list))
    save_folder_3pt = general.mk_outpath(output_link,cfg_bfn,"Pion_3pt",str(cfg_list))

    px = 0
    py = 0
    pz_max = 3
    for pz in range(pz_max):
        Pion_v2(ini_file,peram_id,eig_path,cfg_list,nt,nx,Nev,px,py,pz,save_folder_2pt)
        Pion_3pt(ini_file,peram_id,peram_curt_id,eig_path,cfg_list,nt,nx,Nev,px,py,pz,save_folder_3pt)
        # Nuc_v2(ini_file,peram_id,eig_path,cfg_list,nt,nx,Nev,px,py,pz,save_folder_2pt)
        # Nuc_3pt(ini_file, peram_id, peram_curt_id, eig_path, cfg_list, nt,nx,Nev,px,py,pz,save_folder_3pt)







###############mearment##########################
    print(f"""\
        </measurement>
    </ele>
""",file=ini_file)

    ini_file.close()


def read_peram(xml_file,cfg_list,file_path,peram_id):

    print(f"""\
            <ele>
                <Name>read_peram</Name>
                <parameter>  
                    <cfg_list>{cfg_list}</cfg_list>
                    <file_path>{file_path}</file_path>
                </parameter>
                <global_out>
                    <param_id>{peram_id}</param_id>
                </global_out>
            </ele>
""",file=xml_file)
    return 0
def read_peram_sun_cur(xml_file, peram_curt_path,cfg_list,Nev1,Ntsc,Ncurt,Nz,Nmpi,peram_id):
    print(f"""

            <ele>
                <Name>read_peram_sun_cur</Name>
                <parameter>  
                    <folder_path>{peram_curt_path}</folder_path>
                    <cfg_list>{cfg_list}</cfg_list>
                    <Nev1>{Nev1}</Nev1>
                    <Ntsc>{Ntsc}</Ntsc>
                    <Ncurt>{Ncurt}</Ncurt>
                    <Nz>{Nz}</Nz>
                    <Nmpi>{Nmpi}</Nmpi>
                </parameter>
                <global_out>
                    <param_id>{peram_id}</param_id>
                </global_out>
            </ele>

""",file=xml_file)
    return 0
# def read_peram_sun_cur(xml_file, peram_curt_path,cfg_list,Nev1,Ntsc,Ncurt,Nz,peram_id):
#     print(f"""

#             <ele>
#                 <Name>read_peram_sun_cur</Name>
#                 <parameter>  
#                     <folder_path>{peram_curt_path}</folder_path>
#                     <cfg_list>{cfg_list}</cfg_list>
#                     <Nev1>{Nev1}</Nev1>
#                     <Ntsc>{Ntsc}</Ntsc>
#                     <Ncurt>{Ncurt}</Ncurt>
#                     <Nz>{Nz}</Nz>
#                 </parameter>
#                 <global_out>
#                     <param_id>{peram_id}</param_id>
#                 </global_out>
#             </ele>

# """,file=xml_file)
#     return 0

def Nuc_v2(xml_file,peram_id,eig_path,cfg_list,nt,nx,Nev,px,py,pz,save_folder):
    print(f"""

            <ele>
                <Name>Nuc_v2</Name>
                <parameter>  
                    <eig_path>{eig_path}</eig_path>
                    <cfg_list>{cfg_list}</cfg_list>
                    <nt>{nt}</nt>
                    <nx>{nx}</nx>
                    <Nev>{Nev}</Nev>
                    <px>{px}</px>
                    <py>{py}</py>
                    <pz>{pz}</pz>
                    <save_folder>{save_folder}</save_folder>
                </parameter>
                <global_input>
                    <peram_id>{peram_id}</peram_id>
                </global_input>
            </ele> 

""",file=xml_file)
    return 0

def Pion_v2(xml_file,peram_id,eig_path,cfg_list,nt,nx,Nev,px,py,pz,save_folder):
    print(f"""
            <ele>
                <Name>Pion_v2</Name>
                <parameter>  
                    <eig_path>{eig_path}</eig_path>
                    <cfg_list>{cfg_list}</cfg_list>
                    <nt>{nt}</nt>
                    <nx>{nx}</nx>
                    <Nev>{Nev}</Nev>
                    <px>{px}</px>
                    <py>{py}</py>
                    <pz>{pz}</pz>
                    <save_folder>{save_folder}</save_folder>
                </parameter>
                <global_input>
                    <peram_id>{peram_id}</peram_id>
                </global_input>
            </ele> 
""",file=xml_file)
    return 0

def Pion_3pt(xml_file,peram_id,peram_curt_id,eig_path,cfg_list,nt,nx,Nev,px,py,pz,save_folder):
    print(f"""

            <ele>
                <Name>Pion_3pt</Name>
                <parameter>  
                    <eig_path>{eig_path}</eig_path>
                    <cfg_list>{cfg_list}</cfg_list>
                    <nt>{nt}</nt>
                    <nx>{nx}</nx>
                    <Nev>{Nev}</Nev>
                    <px>{px}</px>
                    <py>{py}</py>
                    <pz>{pz}</pz>
                    <save_folder>{save_folder}</save_folder>
                </parameter>
                <global_input>
                    <peram_id>{peram_id}</peram_id>
                    <peram_curt_id>{peram_curt_id}</peram_curt_id>
                </global_input>
            </ele> 
""",file=xml_file)
    return 0

def Nuc_3pt(xml_file,peram_id,peram_curt_id,eig_path,cfg_list,nt,nx,Nev,px,py,pz,save_folder):
    print(f"""

            <ele>
                <Name>Nuc_3pt</Name>
                <parameter>  
                    <eig_path>{eig_path}</eig_path>
                    <cfg_list>{cfg_list}</cfg_list>
                    <nt>{nt}</nt>
                    <nx>{nx}</nx>
                    <Nev>{Nev}</Nev>
                    <px>{px}</px>
                    <py>{py}</py>
                    <pz>{pz}</pz>
                    <save_folder>{save_folder}</save_folder>
                </parameter>
                <global_input>
                    <peram_id>{peram_id}</peram_id>
                    <peram_curt_id>{peram_curt_id}</peram_curt_id>
                </global_input>
            </ele> 

""",file=xml_file)

if __name__ == '__main__':
    main()
