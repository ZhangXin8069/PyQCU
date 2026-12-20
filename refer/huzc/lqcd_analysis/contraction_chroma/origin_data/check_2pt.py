import numpy
import pickle
import matplotlib.pyplot as plt
plt.switch_backend('Agg')

output = "./"

pkl_file = "/public/home/huzhch/olg.LQCD_analysis/quark_mass_joint_fit/output/2pt_beta6.20_mu-0.2770_ms-0.2400_L24x72/origin_data/ds100001515_psk_p505050_m-0.2770.pickle"
twopt_o = pickle.load(open(pkl_file,'rb'))
twopt = twopt_o.cfunc_re
print(twopt.shape)
cfg_num = twopt.shape[0]




def core_plot_2pt_3pt():
    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    colors=["black","red","violet","blue","green","blue","palegreen","cyan","darkorchid","violet"]
    markers=["o","<","x","+",">","s","v","star"]
    size = [0.13,0.1,0.82,0.8]                                                  ##left,buttom, wide ,high
    ax1 = plt.axes(size)


    def plot_delt():
        x =  numpy.array(range(cfg_num))
        y =  twopt[:,tsnk]

        ax1.plot(
            x,y,
            linewidth=0 ,
            marker=markers[im], markersize=6,color=colors[im],
            label = f'$t=${tsnk}',
            fillstyle='none'
        )

    # jack_2pt,jack_3pt = jack_3pt_2pt(tsnk)
    # x = numpy.array(range(100))+ 1
    # n_arr = numpy.array([[ [ n+1  for i in range(Nt)]  for n in range(eig_max)] for j in range(cfg_num)])
    # jack_2pt =  jack_2pt/n_arr
    # jack_3pt =  jack_3pt/n_arr

    # two_ne   =   numpy.array([ [jack_2pt[cfg,eig,tsnk]/jack_2pt[cfg,-1,tsnk]  for eig in range(eig_max)] for cfg in range(cfg_num)  ])   #cfg,eig,time
    # y        =   gvar.gvar( numpy.mean( two_ne,axis=0), cfg_num**0.5*numpy.std(two_ne,axis=0))
    # three_ne   =   numpy.array([ [ numpy.mean(jack_3pt[cfg,eig,1:tsnk])/jack_2pt[cfg,-1,tsnk]  for eig in range(eig_max)] for cfg in range(cfg_num)  ])   #cfg,eig,time
    # z          =   gvar.gvar( numpy.mean( three_ne,axis=0), cfg_num**0.5*numpy.std(three_ne,axis=0))

    # ratio      = numpy.array([ [ numpy.mean(jack_3pt[cfg,eig,1:tsnk])/jack_2pt[cfg,eig,tsnk]  for eig in range(eig_max)] for cfg in range(cfg_num)  ])   #cfg,eig,timenumpy.array()
    # r          =   gvar.gvar( numpy.mean( ratio,axis=0), cfg_num**0.5*numpy.std(ratio,axis=0))
    im = -1
    for tsnk in range(6,36,6):
        im = im + 1
        plot_delt()

    # exit()

    # z = numpy.mean(three[:,1:tsnk],axis=1)/n_arr
    # r = numpy.mean(three[:,1:tsnk],axis=1)/two[:,tsnk]



    # im = im + 1
    # bar_ratio = ratio(tseq)
    # plot_delt()

    # plt.yscale('log')
    plt.grid(False)
    plt.xlabel(r'$N_{e}$',fontsize=30,labelpad = 3)	# x-axis title
    plt.ylabel(r'$q(x)$',fontsize=30,labelpad = 3)	# x-axis title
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
    plt.gca().set( xlim=(0, 550))
    # plt.gca().set( ylim=(0.4,1.2 ))

    # plt.title(
    #     f"Pion $t_s =${tsnk}",fontsize=30,color = 'black'
    # )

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
    fig_save = f"./{output}/check_2pt.png"
    plt.savefig(fig_save)
    print(f"save Twopt figure to [{fig_save}]")
# core_plot()





    return 0

core_plot_2pt_3pt()