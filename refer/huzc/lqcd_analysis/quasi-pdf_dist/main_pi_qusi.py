import numpy
import os
import sys  
import include.include_general as general
import include.clover.include_information_clover as info_clover



def main():

    xml_path = sys.argv[1]
    cfg_list = int(sys.argv[2])
    hadron   = sys.argv[3]
    ##################################  
    ini_file = open(xml_path,'w')
    ens = int(sys.argv[4])
    # cfg_list = 9900

    clover_info = info_clover.Information_clover()
    cfg_name = clover_info.setup["cfg_name"][ens]
    cfg_bfn  = clover_info.setup["cfg_bfn_arr"][ens]
    nt       = clover_info.setup["nt"][ens]
    nx       = clover_info.setup["nx"][ens]
    

    print(cfg_name,cfg_bfn)

    peram_link = "./input/perambulators/{cfg_name}/light/{cfg_list}/"
    output_link = f"./output/"
    print(f" output_link is [{output_link}]")
    output_path = general.mk_outpath(output_link,cfg_name,cfg_list)

    peram_link  = f"./input/perambulators/{cfg_name}/light/{cfg_list}" #beta6.20_mu-0.2770_ms-0.2400_L24x72/light/9900.peram.light.npy
    print(f" peram_link is [{peram_link}]")
    eig_link = f"./input/eigensystem/{cfg_name}/{cfg_list}" 
    print(f" eig_link is [{eig_link}]")
    
    print(f"""\
<?xml version="1.0" encoding="UTF-8"?>
""",file=ini_file)

    print(f"""\
    <ele>
        <measurement>
""",file=ini_file)

    px=0
    py=0
    pz=0
    if ens ==1:
        Nev = 100
        tseq_list = "6 12 18 24 32 34 36"
    elif ens ==7:
        Nev = 200
        tseq_list = "12 24 36 40 48"

###############mearment##########################
    dstl_Qusi_PDF( ini_file, peram_link, eig_link,cfg_list,nt,nx, Nev, px,py,pz, tseq_list, output_path)
    # for tseq in tseq_list: 
    #     Qusi_PDF( ini_file, peram_link, eig_link,cfg_list,nt,nx,Nev, px,py,pz, tseq, output_path)
###############mearment##########################
    print(f"""\
        </measurement>
    </ele>
""",file=ini_file)

    ini_file.close()

def dstl_Qusi_PDF(xml_file,peram_dir,eig_dir,cfg_list,nt,nx,Nev,px,py,pz,tseq,save_folder):
    
    print(f"""\
    
            <ele>
                <Name>dstl_pion_3pt</Name>
                <parameter>  
                    <peram_dir>{peram_dir}</peram_dir>
                    <eig_dir>{eig_dir}</eig_dir>
                    <cfg_list>{cfg_list}</cfg_list>
                    <nt>{nt}</nt>
                    <nx>{nx}</nx>
                    <Nev>{Nev}</Nev>
                    <px>0</px>
                    <py>0</py>
                    <pz>0</pz>
                    <tseq>{tseq}</tseq>
                    <save_folder>{save_folder}</save_folder>
                </parameter>
            </ele> 

    """,file=xml_file)
    return 0

def Qusi_PDF(xml_file,peram_dir,eig_dir,cfg_list,nt,nx,Nev,px,py,pz,tseq,save_folder):
    
    print(f"""\
    
            <ele>
                <Name>Qusi-PDF</Name>
                <parameter>  
                    <peram_dir>{peram_dir}</peram_dir>
                    <eig_dir>{eig_dir}</eig_dir>
                    <cfg_list>{cfg_list}</cfg_list>
                    <nt>{nt}</nt>
                    <nx>{nx}</nx>
                    <Nev>{Nev}</Nev>
                    <px>0</px>
                    <py>0</py>
                    <pz>0</pz>
                    <tseq>{tseq}</tseq>
                    <save_folder>{save_folder}</save_folder>
                </parameter>
            </ele> 

    """,file=xml_file)
    return 0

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

def Pion(xml_file,peram_dir,eig_dir,cfg_list,nt,nx,Nev,px,py,pz,save_folder):
    print(f"""
            <ele>
                <Name>Pion</Name>
                <parameter>  
                    <peram_dir>{peram_dir}</peram_dir>
                    <eig_dir>{eig_dir}</eig_dir>
                    <cfg_list>{cfg_list}</cfg_list>
                    <nt>{nt}</nt>
                    <nx>{nx}</nx>
                    <Nev>{Nev}</Nev>
                    <px>{px}</px>
                    <py>{py}</py>
                    <pz>{pz}</pz>
                    <save_folder>{save_folder}</save_folder>
                </parameter>
            </ele> 
""",file=xml_file)
    return 0
def Nucleon(xml_file,peram_dir,eig_dir,cfg_list,nt,nx,Nev,px,py,pz,save_folder):
    print(f"""
            <ele>
                <Name>Nucleon</Name>
                <parameter>  
                    <peram_dir>{peram_dir}</peram_dir>
                    <eig_dir>{eig_dir}</eig_dir>
                    <cfg_list>{cfg_list}</cfg_list>
                    <nt>{nt}</nt>
                    <nx>{nx}</nx>
                    <Nev>{Nev}</Nev>
                    <px>{px}</px>
                    <py>{py}</py>
                    <pz>{pz}</pz>
                    <save_folder>{save_folder}</save_folder>
                </parameter>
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
