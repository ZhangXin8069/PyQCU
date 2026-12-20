from mpi4py import MPI
import numpy as np,numpy
import math
import matplotlib.pyplot as plt
plt.switch_backend('Agg')
import include.include_object as object
import gvar as gv, gvar
import sys
import random
import pickle
from timeit import default_timer as timer
import pandas
import warnings
import include.include_general as general
import include.hadspec.include_fit_E0 as fit



def main():

    # warnings.filterwarnings("ignore")
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    mpisize = comm.Get_size()

    cfg_list_path = "/public/home/huzc/Applications/lqcd_analysis/contraction_chroma/list_folder/list_beta6.20_mu-0.2770_ms-0.2400_L24x72"
    # cfg_list = [line.strip("\n") for line in open(f"{xml_info.dir['list_folder']}/list_{cfg_name}","r")]
    cfg_list = [line.strip("\n") for line in open(cfg_list_path,"r")]
    mq_list  = ["-0.2770"]
    cfg_num  = len(cfg_list)
    # print(cfg_list)

    mom_list = [0, 1 ,2 ,3 , 4]
    t_src_arr = numpy.array([[0] for i in range(cfg_num)])
    # print(t_src_arr)
    ds = 100001515
    cfg_size = [24,24,24,72]
    tcut = [30,30,20,15,10]

    input_link = "/public/home/huzc/Applications/lqcd_analysis/contraction_chroma/output/1.C24P29/"
    output_link = "./output/1.C24P29_pydata/"
    cfg_name = "beta6.20_mu-0.2770_ms-0.2400_L24x72"
    cfg_bfn  ="C24P29"

    def read_pkl(mom,mq):
        path_save = f"{output_link}/Twopt_{cfg_name}_P{mom}_ds{ds}_m{mq}_psk.pkl"
        return pickle.load(open( path_save, 'rb' ))

    tcut_arr = [36,32,15,12,8]
    twopt = []
    effE  = []
    im = -1
    for mom in mom_list:
        im = im +1
        for mq in mq_list:
            corre =  read_pkl(mom,mq)
            corre.eff_mass(comm,tcut_arr[im],'arcch')

            twopt.append(corre.bar_cfunc_re)
            effE.append(corre.meff.eff_mass)
    print("twopt")
    print(twopt)
    print("effE")
    print(effE)

    def core_plot_2pt():
        plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
        colors=["black","red","violet","blue","green","blue","palegreen","cyan","darkorchid","violet"]
        markers=["o","<","x","+",">","s","v","star"]
        size = [0.13,0.1,0.82,0.8]                                                  ##left,buttom, wide ,high
        ax1 = plt.axes(size)

        def plot_delt():
            x = numpy.array(range(twopt[im].shape[0]))
            y = numpy.array( [twopt[im][i].mean for i in range(twopt[im].shape[0])]  )
            yerr =  numpy.array( [twopt[im][i].sdev for i in range(twopt[im].shape[0])])
            # print(y)
            # print(yerr)
            ax1.errorbar(
                x,y,yerr,
                ecolor=colors[im],
                linewidth=0 ,elinewidth=3,
                marker=markers[im], markersize=15,color=colors[im],
                label = f'$P={mom}$',
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
            )

        im = -1
        for mom in mom_list:
            im = im +1
            plot_delt()

        plt.yscale('log')
        plt.grid(False)
        plt.xlabel(r'$t(a)$',fontsize=30,labelpad = 3)	# x-axis title
        plt.ylabel(r'$C_{\rm 2pt}$',fontsize=30,labelpad = 3)	# x-axis title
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
        plt.gca().set( xlim=(0, 36))
        # plt.gca().set( ylim=(0.25,1.75 ))

        plt.title(
            r"Pion $C_{\rm 2pt}$  with Pz",fontsize=30,color = 'black'
        )

        #leg= ax.legend()
        # leg.get_frame().set_edgecolor('b')
        # leg.get_frame().set_linewidth(0.0)
        leg = ax1.legend(
            loc='best',frameon=False,fontsize=25,ncol=1,
        )
        # leg = ax1.legend(
        #     loc=(0.03,0.2  ),frameon=false,fontsize=20,ncol=2,
        # )
        ax1.spines['top'].set_color('black')  # Set the 'spine' to black
        ax1.spines['bottom'].set_color('black')  # Set the 'spine' to black
        ax1.spines['right'].set_color('black')  # Set the 'spine' to black
        ax1.spines['left'].set_color('black')  # Set the 'spine' to black

        bwith = 4 # Border width set to 2; setting the width of box as 2
        ax1.spines['bottom'].set_linewidth(bwith)
        ax1.spines['left'].set_linewidth(bwith)
        ax1.spines['top'].set_linewidth(bwith)
        ax1.spines['right'].set_linewidth(bwith)
        fig_save = f"{output_link}/Twopt_{cfg_name}_ds{ds}.pdf"
        # f"{output_link}/Twopt_{cfg_name}_P{mom}_ds{ds}_m{mq}_psk.pkl"
        plt.savefig(fig_save)
        print(f"save Twopt figure to [{fig_save}]")




    def core_plot_effE():
        plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
        colors=["black","red","violet","blue","green","blue","palegreen","cyan","darkorchid","violet"]
        markers=["o","<","x","+",">","s","v","star"]
        size = [0.13,0.1,0.82,0.8]                                                  ##left,buttom, wide ,high
        ax1 = plt.axes(size)

        def plot_delt():
            x =     numpy.array(range(effE[im].shape[0]))
            y =     numpy.array( [effE[im][i].mean for i in range(effE[im].shape[0])]  )
            yerr =  numpy.array( [effE[im][i].sdev for i in range(effE[im].shape[0])])
            # print(y)
            # print(yerr)
            ax1.errorbar(
                x,y,yerr,
                ecolor=colors[im],
                linewidth=0 ,elinewidth=3,
                marker=markers[im], markersize=15,color=colors[im],
                label = f'$P={mom}$',
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
            )

        im = -1
        for mom in mom_list:
            im = im +1
            plot_delt()

        # plt.yscale('log')
        plt.grid(False)
        plt.xlabel(r'$t(a)$',fontsize=30,labelpad = 3)	# x-axis title
        plt.ylabel(r'$E_{\rm eff}$',fontsize=30,labelpad = 3)	# x-axis title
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
        plt.gca().set( xlim=(0, 25))
        plt.gca().set( ylim=(0,1.8 ))

        plt.title(
            r"Pion effective mass with Pz",fontsize=30,color = 'black'
        )

        #leg= ax.legend()
        # leg.get_frame().set_edgecolor('b')
        # leg.get_frame().set_linewidth(0.0)
        leg = ax1.legend(
            loc='best',frameon=False,fontsize=25,ncol=1,
        )
        # leg = ax1.legend(
        #     loc=(0.03,0.2  ),frameon=false,fontsize=20,ncol=2,
        # )
        ax1.spines['top'].set_color('black')  # Set the 'spine' to black
        ax1.spines['bottom'].set_color('black')  # Set the 'spine' to black
        ax1.spines['right'].set_color('black')  # Set the 'spine' to black
        ax1.spines['left'].set_color('black')  # Set the 'spine' to black

        bwith = 4 # Border width set to 2; setting the width of box as 2
        ax1.spines['bottom'].set_linewidth(bwith)
        ax1.spines['left'].set_linewidth(bwith)
        ax1.spines['top'].set_linewidth(bwith)
        ax1.spines['right'].set_linewidth(bwith)
        fig_save = f"{output_link}/EffE_{cfg_name}_ds{ds}.pdf"
        # f"{output_link}/Twopt_{cfg_name}_P{mom}_ds{ds}_m{mq}_psk.pkl"
        plt.savefig(fig_save)
        print(f"save effevtive mass figure to [{fig_save}]")



    core_plot_2pt()
    core_plot_effE()


if __name__ == '__main__':
    main()