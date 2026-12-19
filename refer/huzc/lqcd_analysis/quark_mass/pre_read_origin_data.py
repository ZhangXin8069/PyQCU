import numpy
import pickle
import os
import include.include_information_clover
import include.include_object
import  xml.dom.minidom as xmldom
import sys


#-----------------------------------------------------------------------------
def find_file(input_path,keys):
    import os
    ##"input_path" be a str of path
    ##"keys" is a str including key words like "beta6.20_mu-0.2770_ms-0.2400_L24x72 cfg29750 p0 ds100001515 m-0.2750 psk iog"
    arr_key=keys.split()
    files=os.listdir(input_path)
    folder=[]
    for f in files:
        delta=1
        for k in arr_key:
            delta=delta*(k in f) 
        if (delta==1):
            folder.append(f'{input_path}/{f}')
    if not folder:
        print(f">>>>>>>>find_file:err! I don't find {input_path} {keys},exit python3!<<<<<<<<<<")
        exit()
    # print(folder)
    return folder
#-----------------------------------------------------------------------------
def get_tsrc_list_2D(num_tsrc,arr_cfg):
    arr_tsrc = numpy.array( [[int(-1)]*num_tsrc]*arr_cfg.shape[0] )
    c=0
    for cfg in arr_cfg:
        tsrs = numpy.array( [int(line.strip("\n")) for line in open(f"{src_folder}/srt_list_{cfg_name}/{cfg}","r")])
        try:
            arr_tsrc[c,:] = tsrs[:num_tsrc]
            # arr_tsrc[c,:] = tsrs[1:num_tsrc]
        except ValueError:
            print(f"The srt number is not enough. We need {num_tsrc}, but {tsrs.shape[0]}. cfg:{cfg_name}:{cfg}, ")
            exit()
        c=c+1
    return arr_tsrc
#-----------------------------------------------------------------------------


xml_path            = sys.argv[1]
# xml_path            = "ini_sh.xml"
ini_file            = xmldom.parse(xml_path)
ini_file_root       = ini_file.documentElement
ens                 = int(ini_file_root.getElementsByTagName("No_ensemble")[0].firstChild.data)
hardron             = ini_file_root.getElementsByTagName("hardron")[0].firstChild.data
particle            = numpy.array(ini_file_root.getElementsByTagName("particle")[0].firstChild.data.split())
input_path          = ini_file_root.getElementsByTagName("input_path")[0].firstChild.data
list_folder         = ini_file_root.getElementsByTagName("list_folder")[0].firstChild.data
src_folder          = ini_file_root.getElementsByTagName("src_folder")[0].firstChild.data
num_srt             = int(ini_file_root.getElementsByTagName("num_srt")[0].firstChild.data)
output_link         = ini_file_root.getElementsByTagName("output_path")[0].firstChild.data

setup_clv = include.include_information_clover.Information_clover()
cfg_name  = setup_clv.setup['cfg_name'][ens]
size      = [
    int(setup_clv.setup['nx'][ens]),int(setup_clv.setup['nx'][ens]),
    int(setup_clv.setup['nx'][ens]),int(setup_clv.setup['nt'][ens])
]
print(size)
input_link          = f"{input_path}/{cfg_name}"

cfg_list    = numpy.array([line.strip("\n") for line in open(f"{list_folder}/list_{cfg_name}","r")])
print(f"\ncfg_list:start in {cfg_list[0]}, end in {cfg_list[-1]}.\n")
# arr_tsrc_2D = get_tsrc_list_2D(num_tsrc=(int(setup_clv.setup['nt'][ens]/2)),arr_cfg=cfg_list)
arr_tsrc_2D = get_tsrc_list_2D(num_tsrc=num_srt,arr_cfg=cfg_list)
print("check: arr_tsrc_2D,\n",arr_tsrc_2D)

ds_folder_name_arr = ["ds100000715_psk",  "ds100001515_psk",  "ds100001515_wsk"]
ds_arr             = ["100000715","100001515","100001515"]
sink_type_arr      = ["psk","psk","wsk"]




keys_arr = [
    ["conf","t2","temp","chan","gs","mom","t"],
    ["conf","t2","temp","chan","gs","mom","t"],
    ["conf","gs","t"]
]

comdi_arr=[
    ["none","none","none","none","none","505050"],
    ["none","none","none","none","none","505050"],
    ["none","none","none"]
]
# -0.2780 -0.2770 -0.2760

# exit()


#----------------------------------------------------------------------------------------------------
if (hardron=="Pion"):
    output_link         = f"./{output_link}/2pt_{cfg_name}/"
    def input_path(cfg,m,tsrc,num_ds):
        if (hardron=="Pion"):
            path = f"{input_link}/{cfg}/{ds_folder_name_arr[num_ds]}/Twopt_{cfg_name}_cfg{cfg}_p0_ds{ds_arr[num_ds]}_t{tsrc}_m{m}_{sink_type_arr[num_ds]}.iog"
        return path
    # print("ml:",setup_clv.val_mass_arr[int(ens)][0:3])
    m_arr = []
    for i in range(particle.shape[0]):
        m_arr.append(str(setup_clv.val_mass_arr[int(ens)][int(particle[i])]))
    for m in m_arr: 
        for num_ds in range(3):
            comdi   =  comdi_arr[num_ds]
            keys    =  keys_arr[num_ds]
            arr_path_2D = [[ input_path(cfg_list[c],m,tsrc,num_ds) for tsrc in arr_tsrc_2D[c,:] ] for c in range(cfg_list.shape[0])]

            re,im = include.include_object.read2pt_cfg_tsrc(
                arr_1D_cfg=cfg_list, arr_2D_tsrc=arr_tsrc_2D,list_2D_filepath=arr_path_2D,
                size=size,comdition=comdi,intrptr=keys
            )

            tpc=include.include_object.Correlator()
            tpc.initail_with_2Darr(size=size,arr_2D_re=re,arr_2D_im=im)
            print("tpc.cfunc_re:\n",tpc.cfunc_re)
            print("tpc.cfunc_im:\n",tpc.cfunc_im)
            try:
                os.makedirs(f"{output_link}/origin_data/")
            except:
                pass
            pickle.dump(tpc,open(f"{output_link}/origin_data/{ds_folder_name_arr[num_ds]}_p505050_m{m}.pickle","wb"))
            print(f"write origin data to {output_link}/origin_data/{ds_folder_name_arr[num_ds]}_p505050_m{m}.pickle")
#----------------------------------------------------------------------------------------------------
elif (hardron=="Kaon"):
    output_link         = f"./{output_link}/Kaon_{cfg_name}/"
    try:
        os.makedirs(f"{output_link}/origin_data/")
    except:
        pass

    def input_path(cfg,ml,ms,tsrc,num_ds):
        path = f"{input_link}/{cfg}/{ds_folder_name_arr[num_ds]}/Twopt_kyon_{cfg_name}_cfg{cfg}_p0_ds{ds_arr[num_ds]}_t{tsrc}_ml{ml}_ms{ms}_{sink_type_arr[num_ds]}.iog"
        return path
    # exit()
    
    print("ml:",setup_clv.val_mass_arr[int(ens)][0:3])
    print("ms:",setup_clv.val_mass_arr[int(ens)][3:6])

    l=0
    for ml in setup_clv.val_mass_arr[ens][0:3]:
        s=0
        for ms in setup_clv.val_mass_arr[ens][3:6]:  
            for num_ds in range(3):
                comdi   =  comdi_arr[num_ds]
                keys    =  keys_arr[num_ds]
                arr_path_2D = [[ input_path(cfg_list[c],ml,ms,tsrc,num_ds) for tsrc in arr_tsrc_2D[c,:] ] for c in range(cfg_list.shape[0])]

                re,im = include.include_object.read2pt_cfg_tsrc(
                    arr_1D_cfg=cfg_list, 
                    arr_2D_tsrc=arr_tsrc_2D,
                    list_2D_filepath=arr_path_2D,
                    size=size, 
                    comdition=comdi, 
                    intrptr=keys
                )

                tpc=include.include_object.Correlator()
                tpc.initail_with_2Darr(size=size,arr_2D_re=re,arr_2D_im=im)
                print(tpc.cfunc_re)
                print(tpc.cfunc_im)
                try:
                    os.makedirs(f"{output_link}/origin_data/")
                except:
                    pass
                pickle.dump(tpc,open(f"{output_link}/origin_data/{ds_folder_name_arr[num_ds]}_p505050_m{l}{s}.pickle","wb"))
                print(f"write origin data to {output_link}/origin_data/{ds_folder_name_arr[num_ds]}_p505050_m{l}{s}.pickle")
            s=s+1
        l=l+1
        
#----------------------------------------------------------------------------------------------------            
