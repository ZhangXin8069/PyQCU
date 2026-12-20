import matplotlib
import matplotlib.pyplot as plt
from matplotlib import style
plt.switch_backend('Agg')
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
array_m_eff_arcch_mean  =   np.load(f"{output_link}/array_m_eff_arcch_mean.npy")
# print(array_m_eff_arcch_mean)
array_m_eff_arcch_sdev  =   np.load(f"{output_link}/array_m_eff_arcch_sdev.npy")
energy_mean             =   np.load(f"{output_link}/energy_mean.npy")
energy_sdev             =   np.load(f"{output_link}/energy_sdev.npy")
outpath                 =   np.load(f"{output_link}/outpath.npy")
win_start               =   np.load(f"{output_link}/win_start.npy")
win_end                 =   np.load(f"{output_link}/win_end.npy")
quark_mass              =   np.load(f"{output_link}/quark_mass.npy")
cfg_name                =   np.load(f"{output_link}/cfg_name.npy")
func_meff               =   pickle.load(open(f"{output_link}/func_meff.npy",'rb'))

chipt_data_list = [0.0]*particles.shape[0]
for i in range(particles.shape[0]):
    chipt_data_list[i] = pickle.load(
        open(f"{output_link}/../chipt_{cfg_name}/chiptdata_m{quark_mass[i]}.pickle","rb")
    )
print(chipt_data_list[0].m_pi)




array_m_eff_arcch = [ [ gv.gvar(array_m_eff_arcch_mean[i][j],array_m_eff_arcch_sdev[i][j]) for j in range(len(array_m_eff_arcch_mean[i]))] for i in range(len(array_m_eff_arcch_mean)) ]
energy = [ gv.gvar(energy_mean[i], energy_sdev[i]) for i in range(len(energy_mean))]

from include.quark_mass.include_plot_meff import plot_meff,plot_meff4kyon
from include.quark_mass.include_plot_origin_data import plot_origin_data

if meson=="pion":
    plot_meff(
                array_m_eff_arcch, energy,    outpath,     func_meff,
                win_start,         win_end,   quark_mass,  cfg_name,
                particles,xlim,
                output_link
    )
    joint_data = []
    for p in range(len(particles)):
        joint_data.append(
            pickle.load(open(f"{output_link}/m_p_{quark_mass[p]}/joint_data_m{quark_mass[p]}.pickle","rb"))
        )
        # print(joint_data)
        # print(quark_mass[p])
    plot_origin_data(
        quark_mass,joint_data, array_m_eff_arcch, func_meff,
        chipt_data_list,
        win_start, win_end,cfg_name,output_link,
        za,zp
    )


if meson=="kyon":
    plot_meff4kyon(
            array_m_eff_arcch, energy,    outpath,     func_meff,
            win_start,         win_end,   quark_mass,  cfg_name,
            particles,xlim,
            output_link
    )


# import matplotlib
# import matplotlib.pyplot as plt
# from matplotlib import style



# size = [0.13,0.1,0.82,0.8]       ##left,buttom, wide ,high
# plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
# color=["blue","green","red","blue","green","red","blue","green","red"]

# ax1 = plt.axes(size)
