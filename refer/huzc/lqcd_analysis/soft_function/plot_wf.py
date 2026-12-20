from mpi4py import MPI
import numpy as np,numpy
import math
import matplotlib.pyplot as plt
plt.switch_backend('Agg')
import include.include_object as objt
import gvar as gv, gvar
import sys
import random
import pickle
from timeit import default_timer as timer
import pandas
import warnings
import include.include_xmlread as xmlread
import os
import include.MPI.include_MPI_tool as mpi_tool
import include.include_general as general

def main():
    wf_list = pickle.load(open("./wf_list.pickle","rb"))
    print(wf_list)

    l_loop = [0,1,2,3,4,5,6]
    b_loop = [0,1,2,3,4,5,6]

    size = [0.13,0.1,0.82,0.8]                                                  ##left,buttom, wide ,high
    color=["black","blue","green","red","yellow","green","red","blue","green","red"]

    ax = [ 404 for l in l_loop ]
    il=-1
    for l in l_loop:
        plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
        il = il + 1
        ax[il] = plt.axes(size)
#>>>    >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>mass=0<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
            # gev = 0.1973/alttc_arr[int(xml_info.dir['No_ensemble'][0] )]
        gev = gvar.gvar("1.0(0)")

        for ib in range(7):
            xlimend=34
            ax[il].errorbar( numpy.array(wf_list[il][ib].meff.time[1:xlimend])+0.1*ib,
                    [wf_list[il][ib].meff.eff_mass[i].mean*gev.mean for i in range(1,xlimend)],
                    yerr=[wf_list[il][ib].meff.eff_mass[i].sdev*gev.mean for i in range(1,xlimend)],
                ecolor=color[ib],
                linewidth=0 ,elinewidth=3,
                marker='o', markersize=15,color=color[ib],
                label = f'$b={b_loop[ib]}a$',
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
            )


        # plt.gca().set( ylim=( 0.20, 0.70) )
        # t_lst = func_meff['t_lst'][mass]
        # for i in range(len(t_lst)):
        #     # print(func_meff[mass*4+0][i])
        #     # print(t_lst[i])
        #     # print(fit_windows_start[mass])
        #     if (t_lst[i] >= fit_windows_start[mass]):
        #         start=i
        #         break
        # # print(start)
        # for i in range(len(t_lst)):
        #     if t_lst[i] >= fit_windows_end[mass]:
        #      end=i
        #         break

        # ax[il].fill_between(
        #             func_meff['t_lst'][mass][start:end],
        #             func_meff['func_up'][mass][start:end],
        #             func_meff['func_down'][mass][start:end],
        #             alpha=0.6,
        #             color=color[mass]) #? plot fitted function errorband


            plt.grid(False)
            plt.xlabel(r'$t/a$',fontsize=26,labelpad = 3)	# x-axis title
            # plt.ylabel(r'$\tilde{m}_{eff}$',fontsize=30,labelpad = 3)	# x-axis title
            # plt.ylabel(r'$m_{eff}({\rm GeV})$',fontsize=30,labelpad = 3)	# x-axis title
            plt.ylabel(r'$am_{eff}$',fontsize=30,labelpad = 3)	# x-axis title
            #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels
#            plt.gca().set( ylim=( 0.532, 0.801) )
            ax[il].tick_params(axis='both',colors='black'), ## Set axis colors
            ax[il].tick_params( which='major',
                direction='in',
                width=3,length=10,) ## Set major ticks
            ax[il].minorticks_on()    ## Enable minor ticks
            ax[il].tick_params(axis="both",
                which="minor",
                direction="in",
                width=2, length=6)## Set minor ticks
            plt.xticks(fontsize=30)
            plt.yticks(fontsize=30)
            ax[il].xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
            ax[il].yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
            plt.gca().set( xlim=(0, xlimend))

            ## Title
            # str = f"$\rho$_{xml_info.dir['cfg_name'][0]}"
            # plt.title(
            #     rf"{str(xml_info.dir['hardron'][0])}_{clover_info.setup['cfg_bfn_arr'][int(xml_info.dir['No_ensemble'][0])]}",
            #     fontsize=30,
            #     color = 'black'
            # )
            plt.title(
                f"$\ell={l}$",fontsize=30,color = 'black'
            )

            #leg= ax.legend()
            # leg.get_frame().set_edgecolor('b')
            # leg.get_frame().set_linewidth(0.0)
            leg = ax[il].legend(
                loc='best',frameon=False,fontsize=25,ncol=5,
            )
            # leg = ax[il].legend(
            #     loc=(0.03,0.2  ),frameon=false,fontsize=20,ncol=2,
            # )
            ax[il].spines['top'].set_color('black')  # Set the 'spine' to black
            ax[il].spines['bottom'].set_color('black')  # Set the 'spine' to black
            ax[il].spines['right'].set_color('black')  # Set the 'spine' to black
            ax[il].spines['left'].set_color('black')  # Set the 'spine' to black

            bwith = 4 # Border width set to 2; setting the width of box as 2
            ax[il].spines['bottom'].set_linewidth(bwith)
            ax[il].spines['left'].set_linewidth(bwith)
            ax[il].spines['top'].set_linewidth(bwith)
            ax[il].spines['right'].set_linewidth(bwith)





        # plt.savefig(f"./{xml_info.dir['output_link'][0]}/meff_rho_{xml_info.dir['cfg_name'][0]}.png")
            plt.savefig(f"temp_{l}.png")

        # print( f"rho effective mass --> ./{xml_info.dir['output_link'][0]}/meff_rho_{xml_info.dir['cfg_name'][0]}.png" )


    ax = [ 404 for l in l_loop ]
    il=-1
    for l in l_loop:
        plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
        il = il + 1
        ax[il] = plt.axes(size)
#>>>    >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>mass=0<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
            # gev = 0.1973/alttc_arr[int(xml_info.dir['No_ensemble'][0] )]
        gev = gvar.gvar("1.0(0)")
        t_arr = numpy.array(range(72))
        for ib in range(7):
            xlimend=34
            # print(numpy.array([wf_list[il][ib].bar_cfunc_re[i].sdev*gev.mean for i in range(0,xlimend)]))
            # print(wf_list[il][ib].bar_cfunc_re)
            ax[il].errorbar( [t_arr[i]+0.1*ib  for i in range(0,xlimend)],
                numpy.array([wf_list[il][ib].bar_cfunc_re[i].mean*gev.mean for i in range(0,xlimend)]),
                yerr=numpy.array([wf_list[il][ib].bar_cfunc_re[i].sdev*gev.mean for i in range(0,xlimend)]),
            ecolor=color[ib],
            linewidth=0 ,elinewidth=3,
            marker='o', markersize=15,color=color[ib],
            label = f'$b={b_loop[ib]}a$',
            capthick=5,                         # Error cap width
            capsize=5,                          # Error cap size
            mew=1,
            linestyle="none",
            fillstyle='none'
            )

        # plt.gca().set( ylim=( 0.20, 0.70) )
        # t_lst = func_meff['t_lst'][mass]
        # for i in range(len(t_lst)):
        #     # print(func_meff[mass*4+0][i])
        #     # print(t_lst[i])
        #     # print(fit_windows_start[mass])
        #     if (t_lst[i] >= fit_windows_start[mass]):
        #         start=i
        #         break
        # # print(start)
        # for i in range(len(t_lst)):
        #     if t_lst[i] >= fit_windows_end[mass]:
        #      end=i
        #         break

        # ax[il].fill_between(
        #             func_meff['t_lst'][mass][start:end],
        #             func_meff['func_up'][mass][start:end],
        #             func_meff['func_down'][mass][start:end],
        #             alpha=0.6,
        #             color=color[mass]) #? plot fitted function errorband


            plt.grid(False)
            plt.xlabel(r'$t/a$',fontsize=26,labelpad = 3)	# x-axis title
            # plt.ylabel(r'$\tilde{m}_{eff}$',fontsize=30,labelpad = 3)	# x-axis title
            # plt.ylabel(r'$m_{eff}({\rm GeV})$',fontsize=30,labelpad = 3)	# x-axis title
            plt.ylabel(r'$am_{eff}$',fontsize=30,labelpad = 3)	# x-axis title
            #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels
#            plt.gca().set( ylim=( 0.532, 0.801) )
            ax[il].tick_params(axis='both',colors='black'), ## Set axis colors
            ax[il].tick_params( which='major',
                direction='in',
                width=3,length=10,) ## Set major ticks
            ax[il].minorticks_on()    ## Enable minor ticks
            ax[il].tick_params(axis="both",
                which="minor",
                direction="in",
                width=2, length=6)## Set minor ticks
            plt.xticks(fontsize=30)
            plt.yticks(fontsize=30)
            ax[il].xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
            ax[il].yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
            plt.gca().set( xlim=(0, xlimend))

            ## Title
            # str = f"$\rho$_{xml_info.dir['cfg_name'][0]}"
            # plt.title(
            #     rf"{str(xml_info.dir['hardron'][0])}_{clover_info.setup['cfg_bfn_arr'][int(xml_info.dir['No_ensemble'][0])]}",
            #     fontsize=30,
            #     color = 'black'
            # )
            plt.title(
                f"$ratio-\ell={l}$",fontsize=30,color = 'black'
            )

            #leg= ax.legend()
            # leg.get_frame().set_edgecolor('b')
            # leg.get_frame().set_linewidth(0.0)
            leg = ax[il].legend(
                loc='best',frameon=False,fontsize=25,ncol=5,
            )
            # leg = ax[il].legend(
            #     loc=(0.03,0.2  ),frameon=false,fontsize=20,ncol=2,
            # )
            ax[il].spines['top'].set_color('black')  # Set the 'spine' to black
            ax[il].spines['bottom'].set_color('black')  # Set the 'spine' to black
            ax[il].spines['right'].set_color('black')  # Set the 'spine' to black
            ax[il].spines['left'].set_color('black')  # Set the 'spine' to black

            bwith = 4 # Border width set to 2; setting the width of box as 2
            ax[il].spines['bottom'].set_linewidth(bwith)
            ax[il].spines['left'].set_linewidth(bwith)
            ax[il].spines['top'].set_linewidth(bwith)
            ax[il].spines['right'].set_linewidth(bwith)





        # plt.savefig(f"./{xml_info.dir['output_link'][0]}/meff_rho_{xml_info.dir['cfg_name'][0]}.png")
        plt.savefig(f"ratio-temp_{l}.png")

        # print( f"rho effective mass --> ./{xml_info.dir['output_link'][0]}/meff_rho_{xml_info.dir['cfg_name'][0]}.png" )












    return 0
if __name__ == '__main__':
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    import traceback
    try:
        main()
    except Exception as e:
        general.cprint(f"Error in process {rank}: {str(e)}")
        traceback.print_exc()
        comm.Abort(1)


