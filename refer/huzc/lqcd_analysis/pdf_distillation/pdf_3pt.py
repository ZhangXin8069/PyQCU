from mpi4py import MPI
from mpi4py.util import pkl5
import numpy as np,numpy
import math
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
import include.distillation.include_distillation as distillation
import include.distillation.include_hadron as hadron
def main():
    warnings.filterwarnings("ignore")
    # comm = MPI.COMM_WORLD
    comm = pkl5.Intracomm(MPI.COMM_WORLD)  # comm wrapper
    rank = comm.Get_rank()
    mpisize = comm.Get_size()
    root = (rank==0)
    cfg_list = [int(line.strip("\n")) for line in open(f"./list_folder/list_beta6.20_mu-0.2770_ms-0.2400_L24x72","r")]
    print(cfg_list)
    cfg_num = len(cfg_list)
    mom = "001"
    folder_path = "./output/out_test_8.3/"

    data_3pt = numpy.zeros((cfg_num,25,11),dtype=complex)
    ic = -1
    for li in cfg_list:
        ic = ic+1
        #pion
        file_path   = folder_path + f"/1.C24P29/Pion_3pt/{li}/Pion_3pt_cfg{li}_P{mom}.pickle"
        #nuc
        # file_path   = folder_path + f"/1.C24P29/Nuc_3pt/{li}/Two_Nuc_3pt_cfg{li}_m-0.2770_P{mom}.pickle"
        data_3pt[ic] = pickle.load(open(file_path,'rb'))
        # print(ic,"\n",data[0,:,5])
        print( general.get_func_name(),f":load data from file [{file_path}]" )

    data_2pt = numpy.zeros((cfg_num,72),dtype=complex)
    ic = -1
    for li in cfg_list:
       ic = ic+1

       folder_path = "./output/out_test_8.3/"
       #pion
       file_path   = folder_path + f"/1.C24P29/Pion_2pt/{li}/Pion_2pt_cfg{li}_P{mom}.pickle"
       #nuc
       # file_path   = folder_path + f"/1.C24P29/Nuc_3pt/{li}/Two_Nuc_3pt_cfg{li}_m-0.2770_P{mom}.pickle"
       data_2pt[ic] = pickle.load(open(file_path,'rb'))
       print(data_2pt[ic])
       # print(ic,"\n",data[0,:,5])
       print( general.get_func_name(),f":load data from file [{file_path}]" )
    # print(data_2pt)

    size = [24,24,24,72]
    twopt = objt.Correlator()
    twopt.initail_with_2Darr( size, numpy.real(data_2pt),numpy.imag(data_2pt) )
    twopt.jackknife(comm)
    twopt.eff_mass(comm,35,"arcch")
    print('effective mass:',twopt.meff.eff_mass)


    arr_3pt = []

    size = [24,24,24,11]
    for iz in range(25):
        threept = objt.Correlator( )
        threept.initail_with_2Darr( size, numpy.real(data_3pt[:,iz,:]),numpy.imag(data_3pt[:,iz,:]) )
        threept.jackknife(comm)
        print(twopt.bar_cfunc_re[5])
        print(twopt.bar_cfunc_im[5])
        arr_3pt.append(threept)

    pdf_z_re = numpy.array([gvar.gvar(0.,0.) for i in range(25)])
    pdf_z_im = numpy.array([gvar.gvar(0.,0.) for i in range(25)])

    for iz in range(25):
        temp = (arr_3pt[iz].jack_cfunc_re[:,5] + 1j*arr_3pt[iz].jack_cfunc_im[:,5]) / ( twopt.jack_cfunc_re[:,10] + 1j * twopt.jack_cfunc_im[:,10] )       #normalization
        print(temp)
        temp_re = np.real(temp)
        temp_im = np.imag(temp)
        # temp = arr_cotor[iz].jack_cfunc_re[:,5]
        # pdf_z_re[iz] = gvar.gvar(np.mean(temp),np.sqrt(len(cfg_list)-1)*np.std(temp))
        pdf_z_re[iz] = gvar.gvar( np.mean(temp_re), np.sqrt(len(cfg_list)-1)* np.std(temp_re))
        pdf_z_im[iz] = gvar.gvar( np.mean(temp_im), np.sqrt(len(cfg_list)-1)* np.std(temp_im))
        # pdf_z_im[iz] = gvar.gvar( numpy.imag( np.mean(temp)), np.sqrt(len(cfg_list)-1)* np.imag(np.std(temp)))
        # temp = arr_cotor[iz].jack_cfunc_im[:,5] / arr_cotor[0].jack_cfunc_re[:,5]        #normalization
        # temp = arr_cotor[iz].jack_cfunc_im[:,5]
        # pdf_z_im[iz] = gvar.gvar(np.mean(temp),np.sqrt(len(cfg_list)-1)*np.std(temp))

    print(pdf_z_re)
    print(pdf_z_im)
    # data = pickle.load(open(file_path,'rb'))
    # print(data[:,4,3].re)
     ##plot section
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import style

#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>mass=0<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

    # xlimend=tcut
    size = [0.13,0.1,0.82,0.8]                                                  ##left,buttom, wide ,high
    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    color=["black","blue","green","red","blue","green","red","blue","green","red"]

    ax1 = plt.axes(size)
    mass = 0
    ax1.errorbar(
            numpy.array([iz for iz in range(25)]),
            numpy.array([pdf_z_re[iz].mean for iz in range(25)]),
            yerr=numpy.array([pdf_z_re[iz].sdev for iz in range(25)]),
            ecolor=color[0],
            linewidth=0 ,elinewidth=3,
            marker='o', markersize=15,color=color[mass],
            label = f'$a m_q$',
            capthick=5,                         # Error cap width
            capsize=5,                          # Error cap size
            mew=1,
            linestyle="none",
            fillstyle='none'
        )

    plt.grid(False)
    plt.xlabel(r'$z/a$',fontsize=30,labelpad = 3)	# x-axis title
    plt.ylabel(r'$f(z)/f(0)$',fontsize=30,labelpad = 3)	# x-axis title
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
    # plt.gca().set( ylim=(0,1.0))
    leg = ax1.legend(
        loc='best',frameon=False,fontsize=25,ncol=3,
    )
    ax1.spines['top'].set_color('black')  # Set the 'spine' to black
    ax1.spines['bottom'].set_color('black')  # Set the 'spine' to black
    ax1.spines['right'].set_color('black')  # Set the 'spine' to black
    ax1.spines['left'].set_color('black')  # Set the 'spine' to black

    bwith = 4 # Border width set to 2; setting the width of box as 2
    ax1.spines['bottom'].set_linewidth(bwith)
    ax1.spines['left'].set_linewidth(bwith)
    ax1.spines['top'].set_linewidth(bwith)
    ax1.spines['right'].set_linewidth(bwith)
    plt.savefig(f"qusi_pdf_p{mom}_re.png")

#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>mass=0<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    size = [0.13,0.1,0.82,0.8]                                                  ##left,buttom, wide ,high
    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    color=["black","blue","green","red","blue","green","red","blue","green","red"]

    ax1 = plt.axes(size)
    mass = 0
    ax1.errorbar(
        numpy.array([iz for iz in range(25)]),
        numpy.array([pdf_z_im[iz].mean for iz in range(25)]),
        yerr=numpy.array([pdf_z_im[iz].sdev for iz in range(25)]),
        ecolor=color[0],
        linewidth=0 ,elinewidth=3,
        marker='o', markersize=15,color=color[mass],
        label = f'$a m_q$',
        capthick=5,                         # Error cap width
        capsize=5,                          # Error cap size
        mew=1,
        linestyle="none",
        fillstyle='none'
    )

    plt.grid(False)
    plt.xlabel(r'$z/a$',fontsize=30,labelpad = 3)	# x-axis title
    plt.ylabel(r'$IM[f(z)/f(0)]$',fontsize=30,labelpad = 3)	# x-axis title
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
    # plt.gca().set( ylim=(0,1.0))
    leg = ax1.legend(
        loc='best',frameon=False,fontsize=25,ncol=3,
    )
    ax1.spines['top'].set_color('black')  # Set the 'spine' to black
    ax1.spines['bottom'].set_color('black')  # Set the 'spine' to black
    ax1.spines['right'].set_color('black')  # Set the 'spine' to black
    ax1.spines['left'].set_color('black')  # Set the 'spine' to black

    bwith = 4 # Border width set to 2; setting the width of box as 2
    ax1.spines['bottom'].set_linewidth(bwith)
    ax1.spines['left'].set_linewidth(bwith)
    ax1.spines['top'].set_linewidth(bwith)
    ax1.spines['right'].set_linewidth(bwith)
    plt.savefig(f"qusi_pdf_p{mom}_im.png")


def file_tmdwv_list(input_path,cfg_list,qm,p_max,lmax,bmax,zmax):
    # print(len(cfg_list))
    file_list = [["{i}" for i in range(p_max+1)] for j in range(len(cfg_list))]
    i=0
    for li in cfg_list:
        j=0
        for p in range(p_max+1):
            file_name =str( f"{input_path}/tmdwf/{li}/Tmdwf_qm{qm}_mom{p}_l{lmax}_b{bmax}_z{zmax}.iog")
            if os.path.exists(file_name):
                file_list[i][j] = file_name
            else:
                print(file_name,"does not exist!")
                exit()
            j=j+1
        i=i+1
    return file_list

def mk_outpath(*para):
    import os
    out = "./"
    for f1 in para:
        out = out +"/"+ f1
        if not os.path.exists(out):
            os.mkdir(out)
    return out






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


