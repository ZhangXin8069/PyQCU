from mpi4py import MPI
import numpy as np,numpy
import math
import matplotlib.pyplot as plt
import include.include_object as object
import gvar as gv,gvar
import sys
import random
import pickle
from timeit import default_timer as timer
import pandas
import gc


def include_bin():
    t000 = timer()
    import warnings
    warnings.filterwarnings("ignore")
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    mpisize = comm.Get_size()

    func_name="include_bin"


    # np.set_printoptions(threshold = 1000000)
    if(rank==0):
        print("py: (part1) I am reading the initial file data.")
    import  xml.dom.minidom as xmldom
    xml_path            = sys.argv[1]
    ini_file            = xmldom.parse(xml_path)
    ini_file_root       = ini_file.documentElement
    cfg_bfn             = ini_file_root.getElementsByTagName("cfg_bfn")[0].firstChild.data
    cfg_name            = ini_file_root.getElementsByTagName("cfg_name")[0].firstChild.data
    arr_input_path      = ini_file_root.getElementsByTagName("input_path")[0].firstChild.data.split()
    keys_PPwp           = ini_file_root.getElementsByTagName("keys_PPwp")[0].firstChild.data.split()
    keys_APwp           = ini_file_root.getElementsByTagName("keys_APwp")[0].firstChild.data.split()
    keys_PPww           = ini_file_root.getElementsByTagName("keys_PPww")[0].firstChild.data.split()
    quark_mass          = ini_file_root.getElementsByTagName("quark_mass")[0].firstChild.data.split(' ')
    particle            = ini_file_root.getElementsByTagName("particle")[0].firstChild.data.split()
    if rank==0:
        print(particle)
    arr_alttc           = ini_file_root.getElementsByTagName("alttc")[0].firstChild.data.split(' ')
    size                = ini_file_root.getElementsByTagName("size")[0].firstChild.data.split()
    fit_mod             = ini_file_root.getElementsByTagName("fit_mod")[0].firstChild.data
    if rank ==0:
        print(func_name,"--"," fit_mod:",fit_mod)
    outpath             = ini_file_root.getElementsByTagName("outpath")[0].firstChild.data.split()
    z_p,z_a             = ini_file_root.getElementsByTagName("RC")[0].firstChild.data.split()
    output_link         = ini_file_root.getElementsByTagName("output_link")[0].firstChild.data
    fit_correlation     = ini_file_root.getElementsByTagName("fit_correlation")[0].firstChild.data
    if (fit_correlation=="True"):
        fit_correlation=bool(1)
    elif (fit_correlation=="False"):
        fit_correlation=bool(0)
    fit_windows_start   = ini_file_root.getElementsByTagName("fit_windows_start")[0].firstChild.data.split()
    fit_windows_end     = ini_file_root.getElementsByTagName("fit_windows_end")[0].firstChild.data.split()
    one2E               = ini_file_root.getElementsByTagName("one2E")[0].firstChild.data.split()
    list_path           = ini_file_root.getElementsByTagName("list_path")[0].firstChild.data
    resample_type       = ini_file_root.getElementsByTagName("resample_type")[0].firstChild.data

    if (rank==0):
        print("resample_type=",resample_type)


    size     = [int(a) for a in size]
    print(list_path)
    cfg_list = [line.strip("\n") for line in open(f"{list_path}","r")]
    cfg_list = cfg_list[:]
    if (rank==0):
        print('cfg_list=',cfg_list)
        print(f'>>>>>>>>>>>>>>>>num_cfg={len(cfg_list)}<<<<<<<<<<<<<<<<<<<<<')

    def readpart(keys,symmetry):
        # two_pt = object.Correlator()
        if rank==0:
            print("read origin file:","\"",keys,"\"")
        two_pt = pickle.load(open(keys,"rb"))
        # print(two_pt.cfunc_re.shape)
        two_pt.resample_type = resample_type
        # two_pt.initial(comm, keys, cfg_list, size, input_path)
        two_pt.ave_fwd_bcwd(comm,symmetry)
        # if (two_pt.resample_type == "Jackknife"):                                                               #0:symmetry; 1:anti-symmetry
        #     two_pt.jackknife(comm)
        # elif (two_pt.resample_type == "Bootstrap"):
        #     random.seed(0)
        #     two_pt.bootstrop(comm,nb=4000)
        if rank==0:
            return two_pt
        else:
            del two_pt
            return 0

    # readpart(key_PPwp[0], symmetry=0)
    input_path = arr_input_path[0]
    if (rank==0):
        tic = timer()
        print("----------py: I am reading array_2pt_PP_wp----------")
    array_2pt_PP_wp = [object.Correlator()]*len(quark_mass)
    for qm in range(len(quark_mass)):
        array_2pt_PP_wp[qm]=readpart(keys_PPwp[qm], symmetry=0)
    if (rank==0):
        toc = timer()
        print(f"py: reading array_2pt_PP_wp iog used time:{toc-tic}")
    comm.Barrier()

    print(array_2pt_PP_wp[0].cfunc_re)
    def bin(two_pt,num_bin):
        new_2pt = object.Correlator()

        matrix = two_pt.cfunc_re
        num_time = matrix.shape[1]
        num_cfg = matrix.shape[0]
        new_matrix = numpy.array([[0.0 for t in range(num_time)] for cfg in range(int(num_cfg/num_bin))])
        for cfg in range(int(num_cfg/num_bin)):
            for i in range(num_bin):
                new_matrix[cfg,:] = new_matrix[cfg,:] + matrix[num_bin*cfg+i,:]/num_bin
        new_2pt.cfunc_re = new_matrix
        new_2pt.numf = new_matrix.shape[0]
        new_2pt.size = two_pt.size

        matrix = two_pt.cfunc_im
        num_time = matrix.shape[1]
        num_cfg = matrix.shape[0]
        new_matrix = numpy.array([[0.0 for t in range(num_time)] for cfg in range(int(num_cfg/num_bin))])
        for cfg in range(int(num_cfg/num_bin)):
            for i in range(num_bin):
                new_matrix[cfg,:] = new_matrix[cfg,:] + matrix[num_bin*cfg+i,:]/num_bin
        new_2pt.cfunc_im = new_matrix

        return new_2pt

    array_2pt_t30 = numpy.array([gvar.gvar("0.0(0.0)") for i in range(6)])
    i=0
    for num_bin in [1,2,3,4,5,6]:
        two_pt = bin(two_pt=array_2pt_PP_wp[0],num_bin=num_bin)
        two_pt.bootstrop(comm,nb=2000)
        array_2pt_t30[i] = two_pt.bar_btstrp_cfunc_re[30]
        i=i+1
    print(array_2pt_t30)
    plot_bin(
        x_plot=[1,2,3,4,5,6],
        y_plot=array_2pt_t30,
        ylabel="2pt(t=30)",
        title ="bin for H48P32",
        figure_path = "/home/huzhch/LQCD_analysis/quark_mass_joint_fit/output/2pt_beta6.72_mu-0.1850_ms-0.1700_L48x144/bin/bin_2pt.png"
    )

    from include.include_meff import meff_arcch_sample_pall
    array_meff_t30 = numpy.array([gvar.gvar("0.0(0.0)") for i in range(6)])
    i=0
    for num_bin in [1,2,3,4,5,6]:
        two_pt = bin(two_pt=array_2pt_PP_wp[0],num_bin=num_bin)
        two_pt.resample_type = "Bootstrap"
        two_pt.bootstrop(comm,nb=2000)
        m_eff = meff_arcch_sample_pall(comm, Correlator = two_pt)
        array_meff_t30[i] = m_eff[30]
        i=i+1
    print(array_meff_t30)
    plot_bin(
        x_plot=[1,2,3,4,5,6],
        y_plot=array_meff_t30,
        ylabel=r"$m_{eff}(t=30)$",
        title ="bin for H48P32",
        figure_path = "/home/huzhch/LQCD_analysis/quark_mass_joint_fit/output/2pt_beta6.72_mu-0.1850_ms-0.1700_L48x144/bin/bin_meff.png"
    )


def plot_bin( x_plot,y_plot,ylabel,title,figure_path):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import style
    import numpy as np
    import gvar as gv

    size = [0.13,0.1,0.82,0.8]       ##left,buttom, wide ,high
    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    color=["blue","green","red","blue","green","red","blue","green","red"]
    ax1 = plt.axes(size)

    ax1.errorbar(
        x_plot,
        [y_plot[i].mean for i in range(y_plot.shape[0])],
        yerr=[y_plot[i].sdev for i in range(y_plot.shape[0])],
        ecolor="red",
        linewidth=0 ,elinewidth=3,
        marker='o', markersize=10,color="red",
        capthick=5,                         # Error cap width
        capsize=5,                          # Error cap size
        mew=1,
        linestyle="none",
        fillstyle='none'
    )

    leg = ax1.legend(loc='lower right',
                    frameon=False,
                    fontsize=30)

    plt.grid(False)
    plt.xlabel(r'bin',fontsize=30,labelpad = 3)	# x-axis title
    plt.ylabel(ylabel,fontsize=30,labelpad = 3)	# x-axis title
    #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels
    # plt.gca().set( ylim=( 0.08, 0.1) )
    ax1.tick_params(axis='both',colors='black'), ## Set axis colors
    ax1.tick_params( which='major',
        direction='in',
        width=3,length=10,) ## Set major ticks
    ax1.minorticks_on()    ## Enable minor ticks
    ax1.tick_params(axis="both",
        which="minor",
        direction="in",
        width=2, length=6)## Set minor ticks
    plt.xticks(fontsize=30)
    plt.yticks(fontsize=30)
    ax1.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    ax1.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.gca().set( xlim=(0, xlimend))

    ## Title
    plt.title(title, fontsize=30,
            color = 'black')
    #leg= ax.legend()
    # leg.get_frame().set_edgecolor('b')
    # leg.get_frame().set_linewidth(0.0)
    #plt.legend(loc='best')              #Define legend position; here it indicates upper right

    ax1.spines['top'].set_color('black')  # Set the 'spine' to black
    ax1.spines['bottom'].set_color('black')  # Set the 'spine' to black
    ax1.spines['right'].set_color('black')  # Set the 'spine' to black
    ax1.spines['left'].set_color('black')  # Set the 'spine' to black

    bwith = 4 # Border width set to 2; setting the width of box as 2
    ax1.spines['bottom'].set_linewidth(bwith)
    ax1.spines['left'].set_linewidth(bwith)
    ax1.spines['top'].set_linewidth(bwith)
    ax1.spines['right'].set_linewidth(bwith)
    #plt.grid( color = 'black',linestyle='-.',linewidth = 1)

    # ##adding text in figure
    # plt.text(8,1.14,r'$\frac{Z_q}{Z_V}$', fontsize=35, color='black')

    print(
        f"plot -> {figure_path}"
    )
    plt.savefig(f'{figure_path}')
    return 0






if __name__ == '__main__':
    include_bin()
