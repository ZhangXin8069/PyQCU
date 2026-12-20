import matplotlib
import matplotlib.pyplot as plt
from matplotlib import style
import numpy as np
import gvar as gv
import sys
import pickle
import include.include_object

cfg_name      = sys.argv[1]
particles     = np.array([int(a) for a in sys.argv[2].split()])
xlim = int(sys.argv[3])
output_link=sys.argv[4]
meson = sys.argv[5]
za = gv.gvar(sys.argv[6]).mean
zp = gv.gvar(sys.argv[7]).mean

print(za)
print(zp)
# print(particles)
output_link_arr = ["/home/huzhch/LQCD_analysis/quark_mass_joint_fit/output/2pt_beta6.72_mu-0.1850_ms-0.1700_L48x144/", \
                    "/home/huzhch/LQCD_analysis/quark_mass_joint_fit/output_normal/2pt_beta6.72_mu-0.1850_ms-0.1700_L48x144/"]

array_m_eff_arcch_mean  = []
array_m_eff_arcch_sdev  = []
energy_mean             = []
energy_sdev             = []
outpath                 = []
win_start               = []
win_end                 = []
quark_mass              = []
cfg_name                = []
func_meff               = []
chipt_data_list_arr     = []
joint_data_arr          = []

xxx=0
for output_link in output_link_arr:
    array_m_eff_arcch_mean.append(np.load(f"{output_link}/array_m_eff_arcch_mean.npy"))      
    array_m_eff_arcch_sdev.append(np.load(f"{output_link}/array_m_eff_arcch_sdev.npy"))    
    energy_mean.append(np.load(f"{output_link}/energy_mean.npy"))                        
    energy_sdev.append(np.load(f"{output_link}/energy_sdev.npy"))                        
    outpath.append(np.load(f"{output_link}/outpath.npy"))                            
    win_start.append(np.load(f"{output_link}/win_start.npy"))                          
    win_end.append(np.load(f"{output_link}/win_end.npy"))                            
    quark_mass.append(np.load(f"{output_link}/quark_mass.npy"))                         
    cfg_name.append(np.load(f"{output_link}/cfg_name.npy"))                               
    func_meff.append(pickle.load(open(f"{output_link}/func_meff.npy",'rb')))               
    chipt_data_list = [0.0]*particles.shape[0]
    for i in range(particles.shape[0]):
        chipt_data_list[i] = pickle.load(
            open(f"{output_link}/../chipt_{cfg_name[xxx]}/chiptdata_m{quark_mass[xxx][i]}.pickle","rb")
        )
    chipt_data_list_arr.append(chipt_data_list)
    joint_data = []
    for p in range(len(particles)):
        joint_data.append(
            pickle.load(open(f"{output_link}/m_p_{quark_mass[xxx][p]}/joint_data_m{quark_mass[xxx][p]}.pickle","rb"))
        )
    joint_data_arr.append(joint_data)
    xxx=xxx+1

array_m_eff_arcch_arr = []
energy_arr            = []

for outlink in range(2):
    array_m_eff_arcch_arr.append([[gv.gvar(array_m_eff_arcch_mean[outlink][i][j],array_m_eff_arcch_sdev[outlink][i][j]) for j in range(len(array_m_eff_arcch_mean[outlink][i]))] for i in range(len(array_m_eff_arcch_mean[outlink])) ])
    energy_arr.append([ gv.gvar(energy_mean[outlink][i], energy_sdev[outlink][i]) for i in range(len(energy_mean[outlink]))])

# exit()
# from include.include_plot_meff import plot_meff,plot_meff4kyon
from include.include_plot_origin_data import plot_origin_data_cap
# if meson=="pion":
    # plot_meff(  
    #             array_m_eff_arcch, energy,    outpath,     func_meff,
    #             win_start,         win_end,   quark_mass,  cfg_name,
    #             particles,xlim,
    #             output_link
    # )

        # print(joint_data)
        # print(quark_mass[p])
plot_origin_data_cap(
    quark_mass,joint_data_arr, array_m_eff_arcch_arr, func_meff,
    chipt_data_list_arr,
    win_start, win_end,cfg_name,output_link_arr,
    za,zp
)


# if meson=="kyon":
#     plot_meff4kyon(  
#             array_m_eff_arcch, energy,    outpath,     func_meff,
#             win_start,         win_end,   quark_mass,  cfg_name,
#             particles,xlim,
#             output_link
#     )


# # import matplotlib
# # import matplotlib.pyplot as plt
# # from matplotlib import style



# # size = [0.13,0.1,0.82,0.8]       ##left,buttom, wide ,high
# # plt.figure(figsize=(15, 10), dpi=140)  # 设置图像大小
# # color=["blue","green","red","blue","green","red","blue","green","red"]

# # ax1 = plt.axes(size)