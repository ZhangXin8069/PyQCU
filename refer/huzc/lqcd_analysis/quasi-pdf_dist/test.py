import pickle
import numpy
import matplotlib.pyplot as plt
plt.switch_backend('Agg')

path = "./output/beta6.20_mu-0.2770_ms-0.2400_L24x72/"
cfg=10000
two_file = f"{path}/{cfg}/Pion_2pt_cfg{cfg}_P000_eig100.pkl"
print(f"2pt file is [{two_file}]")
# three_file = "Pion_3pt_cfg15000_P000_tseq12_eig100.pkl"
two   = pickle.load(open(two_file,"rb"))
# print(two[99,:])
n_arr = numpy.array(range(1,101))
for tsnk in range(6,20,6):
    three_file = f"{path}/{cfg}/Pion_3pt_cfg{10000}_P000_tseq{tsnk}_eig100.pkl"
    three = pickle.load(open(three_file,"rb"))
    print(f"tsnk={tsnk}:\n",two[:,tsnk]/n_arr)
    print(f"tsnk={tsnk}:\n",numpy.mean(three[:,1:tsnk],axis=1)/n_arr)
    print(f"tsnk={tsnk}:\n",numpy.mean(three[:,1:tsnk],axis=1)/two[:,tsnk])
    # core_plot(n_arr,numpy.real(two[:,tsnk]/n_arr))


def core_plot():
    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    colors=["black","red","violet","blue","green","blue","palegreen","cyan","darkorchid","violet"]
    markers=["o","<","x","+",">","s","v","star"]
    size = [0.13,0.1,0.82,0.8]                                                  ##left,buttom, wide ,high
    ax1 = plt.axes(size)

    def plot_delt(x,y,z,r):
        # x =  numpy.array(range(1,101))
        # y = three_eigen/eig_num_arr/twopt[11]*100
        im = -1
        im = im +1
        ax1.plot(
            x,y,
            linewidth=0 ,
            marker=markers[im], markersize=6,color=colors[im],
            label = r'$C_{2pt}$',
            fillstyle='none'
        )

        im = im +1
        ax1.plot(
            x,z,
            linewidth=0 ,
            marker=markers[im], markersize=6,color=colors[im],
            label = r'$C_{3pt}$',
            fillstyle='none'
        )

        im = im +1
        ax1.plot(
            x,r,
            linewidth=0 ,
            marker=markers[im], markersize=6,color=colors[im],
            label = r'$C_{3pt}/C_{2pt}$',
            fillstyle='none'
        )
        # x = numpy.array(range(twopt[im].shape[0]))
        # y =    numpy.array([bar_ratio[ie].mean for ie in range(100)])
        # yerr = numpy.array([bar_ratio[ie].sdev for ie in range(100)])
        # yerr =  numpy.array( [twopt[im][i].sdev for i in range(twopt[im].shape[0])])
        # ax1.errorbar(
        #     x,y,yerr,
        #     ecolor=colors[im],
        #     linewidth=0 ,elinewidth=3,
        #     marker=markers[im], markersize=10,color=colors[im],
        #     label = f'$t_s={tseq}$',
        #     capthick=5,                         # Error cap width
        #     capsize=5,                          # Error cap size
        #     mew=1,
        #     linestyle="none",
        #     fillstyle='none'
        # )
    im = -1
    for tsnk in [6]:
        # plot_delt(n_arr,numpy.real(two[:,tsnk]/n_arr))
        three_file = f"{path}/{cfg}/Pion_3pt_cfg{10000}_P000_tseq{tsnk}_eig100.pkl"
        three = pickle.load(open(three_file,"rb"))

        x =  n_arr
        y = two[:,tsnk]/n_arr
        z = numpy.mean(three[:,1:tsnk],axis=1)/n_arr
        r = numpy.mean(three[:,1:tsnk],axis=1)/two[:,tsnk]
        print(f"tsnk={tsnk}:\n",two[:,tsnk]/n_arr)
        print(f"tsnk={tsnk}:\n",numpy.mean(three[:,1:tsnk],axis=1)/n_arr)
        print(f"tsnk={tsnk}:\n",numpy.mean(three[:,1:tsnk],axis=1)/two[:,tsnk])
        plot_delt(x,y,z,r)

    # plt.yscale('log')
    plt.grid(False)
    plt.xlabel(r'$N_{e}$',fontsize=30,labelpad = 3)	# x-axis title
    plt.ylabel(r'$C_{2pt}$',fontsize=30,labelpad = 3)	# x-axis title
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
    # plt.gca().set( xlim=(0, 36))
    # plt.gca().set( ylim=(0.25,1.75 ))

    plt.title(
        r"Pion $C_{2pt}$",fontsize=30,color = 'black'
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
    fig_save = f"./twopt_eig.pdf"
    plt.savefig(fig_save)
    print(f"save Twopt figure to [{fig_save}]")
core_plot()





# three = pickle.load(open(three_file,'rb'))


# print(two.shape)
# print(three.shape)
# print(three[99,:])
# print(numpy.mean(three[:,1:11],axis=1))

# print("ratio:",numpy.mean(three[:,1:11],axis=1)/n_arr/two[99,12]*100)
# for i in range(three.shape[0]):
#     print(f"ratio:i--{i}   ",numpy.mean(two[:,12]/n_arr)
