def plot_camparing_qm(dir_1,dir_2):
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import style
    import numpy as np
    m_pi_phy = 0.13498
    m_pi_arr = np.linspace(0,0.3,200)
    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    size = [0.13,0.1,0.82,0.8]       ##left,buttom, wide ,high
    ax_m_q = plt.axes(size)
    ax_m_q.fill_between(
                    1000*m_pi_arr,
                    1000*dir_1['quark_mass_up'],
                    1000*dir_1['quark_mass_down'],
                    alpha=0.6,
                    color="blue",
                    label=f"jack-correlated"
                        )
    ax_m_q.fill_between(
                    1000*m_pi_arr,
                    1000*np.ones_like(m_pi_arr)*dir_1['m_q_phy_up'],
                    1000*np.ones_like(m_pi_arr)*dir_1['m_q_phy_down'],
                    alpha=0.6,
                    color="black",
                    label=f"physical m_q jack"
                        )
    ax_m_q.fill_between(
                    1000*m_pi_arr,
                    1000*dir_2['quark_mass_up'],
                    1000*dir_2['quark_mass_down'],
                    alpha=0.6,
                    color="red",
                    label=f"boots-no-correlated"
                            )
    ax_m_q.fill_between(
                    1000*m_pi_arr,
                    1000*np.ones_like(m_pi_arr)*dir_2['m_q_phy_up'],
                    1000*np.ones_like(m_pi_arr)*dir_2['m_q_phy_down'],
                    alpha=0.6,
                    color="navy",
                    label=f"physical m_q boots"
                        )

    ax_m_q.plot(
                [1000*m_pi_phy for i in range(100)], 1000*np.linspace(-1,1,100), color='black',
                linewidth=3,linestyle="--",
                label="physical pion mass"
                    )

    plt.gca().set( xlim=(127, 144))
    plt.gca().set( ylim=(3.001, 3.599))

    leg = ax_m_q.legend(loc='upper left',
                    frameon=False,
                    fontsize=30)

    plt.grid(False)
    plt.xlabel(r'$m_{\pi}/MeV$',fontsize=30,labelpad = 3)	# x-axis title
    plt.ylabel(r'$m_{q}/MeV$',fontsize=30,labelpad = 3)	# x-axis title
    #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels

    ax_m_q.tick_params(axis='both',colors='black'), ## Set axis colors
    ax_m_q.tick_params( which='major',
        direction='in',
        width=3,length=10,) ## Set major ticks
    ax_m_q.minorticks_on()    ## Enable minor ticks
    ax_m_q.tick_params(axis="both",
        which="minor",
        direction="in",
        width=2, length=6)## Set minor ticks
    plt.xticks(fontsize=30)
    plt.yticks(fontsize=30)
    # plt.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.gca().set( xlim=(0, 25))
    # plt.gca().set( ylim=(0, 0.13))

    ## Title
    # plt.title(f"2pt_l_{cfg_name}", fontsize=30,
            # color = 'black')
    #leg= ax.legend()
    # leg.get_frame().set_edgecolor('b')
    # leg.get_frame().set_linewidth(0.0)
    #plt.legend(loc='best')              #Define legend position; here it indicates upper right

    ax_m_q.spines['top'].set_color('black')  # Set the 'spine' to black
    ax_m_q.spines['bottom'].set_color('black')  # Set the 'spine' to black
    ax_m_q.spines['right'].set_color('black')  # Set the 'spine' to black
    ax_m_q.spines['left'].set_color('black')  # Set the 'spine' to black

    bwith = 4 # Border width set to 2; setting the width of box as 2
    ax_m_q.spines['bottom'].set_linewidth(bwith)
    ax_m_q.spines['left'].set_linewidth(bwith)
    ax_m_q.spines['top'].set_linewidth(bwith)
    ax_m_q.spines['right'].set_linewidth(bwith)
    # plt.savefig(out_figure)

    plt.savefig("./capring_physicalqm.png")
    print("plot quark mass --->> ./capring_physicalqm.png")



def main():
    import pickle
    import numpy as np

    res_boots= pickle.load(open("qm_dir_boots.pickle",'rb'))
    print(res_boots)
    res_jack = pickle.load(open("qm_dir_jack.pickle",'rb'))
    # print(res_jack)
    plot_camparing_qm(res_jack,res_boots)



if __name__=='__main__':
    main()
