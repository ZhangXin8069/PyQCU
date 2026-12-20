import matplotlib
import matplotlib.pyplot as plt
from matplotlib import style
plt.switch_backend('Agg')
import numpy as np
import gvar as gv



def plot_meff(
                arr_meff, arr_fit_E, arr_filename,func_meff, fit_windows_start,fit_windows_end,
                quark_mass,cfg_name,
                particles,xlim,
                output_link
):
    # import matplotlib
    # import matplotlib.pyplot as plt
    # from matplotlib import style
    # plt.switch_backend('Agg')
    # import numpy as np
    # import gvar as gv


    def func_dis_particle(particle,particle_arr):
        delta = 0
        for i in particles:
            if (particle==i):
                delta =1
        return delta


    xlimend=int(xlim/2)
    size = [0.13,0.1,0.82,0.8]       ##left,buttom, wide ,high


    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    color=["blue","green","red","blue","green","red","blue","green","red"]

    ax1 = plt.axes(size)
#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>mass=0<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    mass      = 0
    list_mass = -1
    if (func_dis_particle(mass,particles)):
        list_mass = list_mass+1
        ax1.errorbar( range(2,xlimend+5), [arr_meff[list_mass][i].mean for i in range(2,xlimend+5)],
                        yerr=[arr_meff[list_mass][i].sdev for i in range(2,xlimend+5)],
                        ecolor=color[list_mass],
                        linewidth=0 ,elinewidth=3,
                        marker='o', markersize=10,color=color[list_mass],
                        label = r'$m_q=$'+quark_mass[list_mass],
                        capthick=5,                         # Error cap width
                        capsize=5,                          # Error cap size
                        mew=1,
                        linestyle="none",
                        fillstyle='none'
                        )

        t_lst = func_meff['t_lst'][list_mass]
        for i in range(t_lst.shape[0]):
            # print(func_meff[mass*4+0][i])
            # print(t_lst[i])
            # print(fit_windows_start[list_mass])
            if (t_lst[i] >= fit_windows_start[list_mass]):
                start=i
                break
        # print(start)
        for i in range(t_lst.shape[0]):
            if t_lst[i] >= (fit_windows_end[list_mass]-1):
                end=i
                break
        # print(end)
        # print(func_meff['t_lst'][list_mass][start:end])
        # print(func_meff['func_up'][list_mass][start:end])

        ax1.fill_between(
                    func_meff['t_lst'][list_mass][start:end],
                    func_meff['func_up'][list_mass][start:end],
                    func_meff['func_down'][list_mass][start:end],
                    alpha=0.6,
                    color=color[list_mass]
                            ) #? plot fitted function errorband
    #>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>mass=1<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    mass=1
    if (func_dis_particle(mass,particles)):
        list_mass = list_mass+1
        ax1.errorbar(
                range(1,xlimend+5), [arr_meff[list_mass][i].mean for i in range(1,xlimend+5)],
                yerr=[arr_meff[list_mass][i].sdev for i in range(1,xlimend+5)],
                ecolor=color[list_mass],
                linewidth=0 ,elinewidth=3,
                marker='o', markersize=10,color=color[list_mass],
                label = r'$m_q=$'+quark_mass[list_mass],
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
                )
        t_lst = func_meff['t_lst'][list_mass]
        for i in range(t_lst.shape[0]):
            # print(func_meff[mass*4+0][i])
            if t_lst[i] >= fit_windows_start[list_mass]:
                start=i
                break
        # print(start)
        for i in range(t_lst.shape[0]):
            if t_lst[i] >= (fit_windows_end[list_mass]-1):
                end=i
                break
        # print(end)
        # print(func_meff['t_lst'][list_mass][start:end])
        # print(func_meff['func_up'][list_mass][start:end])

        ax1.fill_between(
                    func_meff['t_lst'][list_mass][start:end],
                    func_meff['func_up'][list_mass][start:end],
                    func_meff['func_down'][list_mass][start:end],
                    alpha=0.6,
                    color=color[list_mass]) #? plot fitted function errorband
        # ax1.fill_between( range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])),
        #             np.ones_like(range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])))*(arr_fit_E[list_mass].mean - arr_fit_E[list_mass].sdev),
        #             np.ones_like(range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])))*(arr_fit_E[list_mass].mean + arr_fit_E[list_mass].sdev),
        #             alpha=0.6,
        #             color=color[list_mass]) #? plot fitted function errorband
#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>mass=2<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    mass=2
    if (func_dis_particle(mass,particles)):
        list_mass = list_mass+1
        ax1.errorbar( range(1,xlimend), [arr_meff[list_mass][i].mean for i in range(1,xlimend)],
                    yerr=[arr_meff[list_mass][i].sdev for i in range(1,xlimend)],
                    ecolor=color[list_mass],
                    linewidth=0 ,elinewidth=3,
                    marker='o', markersize=10,color=color[list_mass],
                    label = r'$m_q=$'+quark_mass[list_mass],
                    capthick=5,                         # Error cap width
                    capsize=5,                          # Error cap size
                    mew=1,
                    linestyle="none",
                    fillstyle='none'
                        )
        t_lst = func_meff['t_lst'][list_mass]
        for i in range(t_lst.shape[0]):
            # print(func_meff[mass*4+0][i])
            if t_lst[i] >= fit_windows_start[list_mass]:
                start=i
                break
        # print(start)
        for i in range(t_lst.shape[0]):
            if t_lst[i] >= (fit_windows_end[list_mass]-1):
                end=i
                break
        # print(end)
        # print(func_meff['t_lst'][list_mass][start:end])
        # print(func_meff['func_up'][list_mass][start:end])

        ax1.fill_between(
                    func_meff['t_lst'][list_mass][start:end],
                    func_meff['func_up'][list_mass][start:end],
                    func_meff['func_down'][list_mass][start:end],
                    alpha=0.6,
                    color=color[list_mass]) #? plot fitted function errorband
    # ax1.fill_between( range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])),
    #             np.ones_like(range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])))*(arr_fit_E[list_mass].mean - arr_fit_E[list_mass].sdev),
    #             np.ones_like(range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])))*(arr_fit_E[list_mass].mean + arr_fit_E[list_mass].sdev),
    #             alpha=0.6,
    #             color=color[list_mass]) #? plot fitted function errorband
    if (func_dis_particle(0,particles) or func_dis_particle(1,particles) or func_dis_particle(2,particles)):

        leg = ax1.legend(loc='lower right',
                    frameon=False,
                    fontsize=30)

        plt.grid(False)
        plt.xlabel(r'$t/$lattice',fontsize=30,labelpad = 3)	# x-axis title
        plt.ylabel(r'$m_{eff}/GeV$',fontsize=30,labelpad = 3)	# x-axis title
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
        plt.gca().set( xlim=(0, xlimend))

        ## Title
        plt.title(f"2pt_l_{cfg_name}", fontsize=30,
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
            f"plot -> {output_link}/2pt_l_{cfg_name}.png"
        )
        plt.savefig(f'{output_link}/2pt_l_{cfg_name}.png')


#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>mass=3<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<

    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    color=["blue","green","red","blue","green","red","blue","green","red"]

    ax1 = plt.axes(size)
    mass=3
    if (func_dis_particle(mass,particles)):
        list_mass = list_mass+1
        ax1.errorbar( range(1,xlimend+5), [arr_meff[list_mass][i].mean for i in range(1,xlimend+5)],
                    yerr=[arr_meff[list_mass][i].sdev for i in range(1,xlimend+5)],
                ecolor=color[list_mass],
                linewidth=0 ,elinewidth=3,
                marker='o', markersize=10,color=color[list_mass],
                label = r'$m_q=$'+quark_mass[list_mass],
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
                )
        t_lst = func_meff['t_lst'][list_mass]
        for i in range(t_lst.shape[0]):
            # print(func_meff[mass*4+0][i])
            if t_lst[i] >= fit_windows_start[list_mass]:
                start=i
                break
        # print(start)
        for i in range(t_lst.shape[0]):
            if t_lst[i] >= (fit_windows_end[list_mass]-1):
                end=i
                break
        # print(end)
        # print(func_meff['t_lst'][list_mass][start:end])
        # print(func_meff['func_up'][list_mass][start:end])

        ax1.fill_between(
                    func_meff['t_lst'][list_mass][start:end],
                    func_meff['func_up'][list_mass][start:end],
                    func_meff['func_down'][list_mass][start:end],
                    alpha=0.6,
                    color=color[list_mass]) #? plot fitted function errorband

        # ax1.fill_between( range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])),
        #             np.ones_like(range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])))*(arr_fit_E[list_mass].mean - arr_fit_E[list_mass].sdev),
        #             np.ones_like(range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])))*(arr_fit_E[list_mass].mean + arr_fit_E[list_mass].sdev),
        #             alpha=0.6,
        #             color=color[list_mass]) #? plot fitted function errorband

    #>>>>>>>>>>>>>>>>>>>>>>>>>>>mass=4<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    mass=4
    if (func_dis_particle(mass,particles)):
        list_mass = list_mass+1
        ax1.errorbar( range(1,xlimend+5), [arr_meff[list_mass][i].mean for i in range(1,xlimend+5)],
                    yerr=[arr_meff[list_mass][i].sdev for i in range(1,xlimend+5)],
                linewidth=0 ,elinewidth=3,
                marker='o', markersize=10,color=color[list_mass],
                label = r'$m_q=$'+quark_mass[list_mass],
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
                )
        t_lst = func_meff['t_lst'][list_mass]
        for i in range(t_lst.shape[0]):
            # print(func_meff[mass*4+0][i])
            if t_lst[i] >= fit_windows_start[list_mass]:
                start=i
                break
        # print(start)
        for i in range(t_lst.shape[0]):
            if t_lst[i] >= (fit_windows_end[list_mass]-1):
                end=i
                break
        # print(end)
        # print(func_meff['t_lst'][list_mass][start:end])
        # print(func_meff['func_up'][list_mass][start:end])

        ax1.fill_between(
                    func_meff['t_lst'][list_mass][start:end],
                    func_meff['func_up'][list_mass][start:end],
                    func_meff['func_down'][list_mass][start:end],
                    alpha=0.6,
                    color=color[list_mass]) #? plot fitted function errorband
        # ax1.fill_between( range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])),
        #             np.ones_like(range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])))*(arr_fit_E[list_mass].mean - arr_fit_E[list_mass].sdev),
        #             np.ones_like(range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])))*(arr_fit_E[list_mass].mean + arr_fit_E[list_mass].sdev),
        #             alpha=0.6,
        #             color=color[list_mass]) #? plot fitted function errorband
#>>>>>>>>>>>>>>>>>>>>>>>>>>>>mass=5<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    mass=5
    if (func_dis_particle(mass,particles)):
        list_mass = list_mass+1
        ax1.errorbar( range(1,xlimend+5), [arr_meff[list_mass][i].mean for i in range(1,xlimend+5)],
                    yerr=[arr_meff[list_mass][i].sdev for i in range(1,xlimend+5)],
                linewidth=0 ,elinewidth=3,
                marker='o', markersize=10,color=color[list_mass],
                label = r'$m_q=$'+quark_mass[list_mass],
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
                )
        t_lst = func_meff['t_lst'][list_mass]
        for i in range(t_lst.shape[0]):
            # print(func_meff[mass*4+0][i])
            if t_lst[i] >= fit_windows_start[list_mass]:
                start=i
                break
        # print(start)
        for i in range(t_lst.shape[0]):
            if t_lst[i] >= (fit_windows_end[list_mass]-1):
                end=i
                break
        # print(end)
        # print(func_meff['t_lst'][list_mass][start:end])
        # print(func_meff['func_up'][list_mass][start:end])

        ax1.fill_between(
                    func_meff['t_lst'][list_mass][start:end],
                    func_meff['func_up'][list_mass][start:end],
                    func_meff['func_down'][list_mass][start:end],
                    alpha=0.6,
                    color=color[list_mass]) #? plot fitted function errorband
    # ax1.fill_between( range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])),
    #             np.ones_like(range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])))*(arr_fit_E[list_mass].mean - arr_fit_E[list_mass].sdev),
    #             np.ones_like(range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])))*(arr_fit_E[list_mass].mean + arr_fit_E[list_mass].sdev),
    #             alpha=0.6,
    #             color=color[list_mass]) #? plot fitted function errorband
    if (func_dis_particle(3,particles) or func_dis_particle(4,particles) or func_dis_particle(5,particles)):
        leg = ax1.legend(loc='lower right',
                    frameon=False,
                    fontsize=30)

        plt.grid(False)
        plt.xlabel(r'$t/$lattice',fontsize=30,labelpad = 3)	# x-axis title
        plt.ylabel(r'$m_{eff}/GeV$',fontsize=30,labelpad = 3)	# x-axis title
        #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels


        plt.gca().set( xlim=(0, xlimend))
        ax1.tick_params(axis='both',colors='black'), ## Set axis colors
        ax1.tick_params( which='major',
            direction='in',
            width=3,length=10,)                     ## Set major ticks
        ax1.minorticks_on()                         ## Enable minor ticks
        ax1.tick_params(axis="both",
            which="minor",
            direction="in",
            width=2, length=6)## Set minor ticks
        plt.xticks(fontsize=30)
        plt.yticks(fontsize=30)
        ax1.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
        ax1.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes


        ## Title
        plt.title(f"2pt_s_{cfg_name}", fontsize=30,
                color = 'black')
        #leg= ax.legend()
        # leg.get_frame().set_edgecolor('b')
        # leg.get_frame().set_linewidth(0.0)
        #plt.legend(loc='best')              #Define legend position; here it indicates upper right

        ax1.spines['top'].set_color('black')    # Set the 'spine' to black
        ax1.spines['bottom'].set_color('black')  # Set the 'spine' to black
        ax1.spines['right'].set_color('black')  # Set the 'spine' to black
        ax1.spines['left'].set_color('black')   # Set the 'spine' to black

        bwith = 4                               # Border width set to 2; setting the width of box as 2
        ax1.spines['bottom'].set_linewidth(bwith)
        ax1.spines['left'].set_linewidth(bwith)
        ax1.spines['top'].set_linewidth(bwith)
        ax1.spines['right'].set_linewidth(bwith)

        print(
            f"plot -> {output_link}/2pt_s_{cfg_name}.png"
        )
        plt.savefig(f'{output_link}/2pt_s_{cfg_name}.png')







#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>mass=6<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    color=["blue","green","red","blue","green","red","blue","green","red"]

    ax1 = plt.axes(size)
    mass=6
    if (func_dis_particle(mass,particles)):
        list_mass = list_mass+1
        print(len(arr_meff))
        ax1.errorbar( range(1,xlimend), [arr_meff[list_mass][i].mean for i in range(1,xlimend)],
                    yerr=[arr_meff[list_mass][i].sdev for i in range(1,xlimend)],
                ecolor=color[list_mass],
                linewidth=0 ,elinewidth=3,
                marker='o', markersize=10,color=color[list_mass],
                label = r'$m_q=$'+quark_mass[list_mass],
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
                )
        t_lst = func_meff['t_lst'][list_mass]
        print(len(t_lst))
        print(len(func_meff['func_up'][list_mass]))
        for i in range(t_lst.shape[0]):
            # print(func_meff[mass*4+0][i])
            if t_lst[i] >= fit_windows_start[list_mass]:
                start=i
                break
        # print(start)
        for i in range(t_lst.shape[0]):
            if t_lst[i] >= (fit_windows_end[list_mass]-1):
                end=i
                break
        # print(end)
        # print(func_meff['t_lst'][list_mass][start:end])
        # print(func_meff['func_up'][list_mass][start:end])

        ax1.fill_between(
                    func_meff['t_lst'][list_mass][start:end],
                    func_meff['func_up'][list_mass][start:end],
                    func_meff['func_down'][list_mass][start:end],
                    alpha=0.6,
                    color=color[list_mass]) #? plot fitted function errorband

        # ax1.fill_between( range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])),
        #             np.ones_like(range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])))*(arr_fit_E[list_mass].mean - arr_fit_E[list_mass].sdev),
        #             np.ones_like(range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])))*(arr_fit_E[list_mass].mean + arr_fit_E[list_mass].sdev),
        #             alpha=0.6,
        #             color=color[list_mass]) #? plot fitted function errorband
#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>mass=7<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    mass=7
    if (func_dis_particle(mass,particles)):
        list_mass = list_mass+1
        ax1.errorbar( range(1,xlimend), [arr_meff[list_mass][i].mean for i in range(1,xlimend)],
                    yerr=[arr_meff[list_mass][i].sdev for i in range(1,xlimend)],
                ecolor=color[list_mass],
                linewidth=0 ,elinewidth=3,
                marker='o', markersize=10,color=color[list_mass],
                label = r'$m_q=$'+quark_mass[list_mass],
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
                )
        t_lst = func_meff['t_lst'][list_mass]
        for i in range(t_lst.shape[0]):
            # print(func_meff[mass*4+0][i])
            if t_lst[i] >= fit_windows_start[list_mass]:
                start=i
                break
        # print(start)
        for i in range(t_lst.shape[0]):
            if t_lst[i] >= (fit_windows_end[list_mass]-1):
                end=i
                break
        # print(end)
        # print(func_meff['t_lst'][list_mass][start:end])
        # print(func_meff['func_up'][list_mass][start:end])

        ax1.fill_between(
                    func_meff['t_lst'][list_mass][start:end],
                    func_meff['func_up'][list_mass][start:end],
                    func_meff['func_down'][list_mass][start:end],
                    alpha=0.6,
                    color=color[list_mass]) #? plot fitted function errorband
        # ax1.fill_between( range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])),
        #             np.ones_like(range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])))*(arr_fit_E[list_mass].mean - arr_fit_E[list_mass].sdev),
        #             np.ones_like(range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])))*(arr_fit_E[list_mass].mean + arr_fit_E[list_mass].sdev),
        #             alpha=0.6,
        #             color='lawngreen') #? plot fitted function errorband
#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>mass=8<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    mass=8
    if (func_dis_particle(mass,particles)):
        list_mass = list_mass+1
        ax1.errorbar( range(1,xlimend+5), [arr_meff[list_mass][i].mean for i in range(1,xlimend+5)],
                    yerr=[arr_meff[list_mass][i].sdev for i in range(1,xlimend+5)],
                ecolor=color[list_mass],
                linewidth=0 ,elinewidth=3,
                marker='o', markersize=10,color=color[list_mass],
                label = r'$m_q=$'+quark_mass[list_mass],
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
            )
        t_lst = func_meff['t_lst'][list_mass]
        for i in range(t_lst.shape[0]):
            # print(func_meff[mass*4+0][i])
            if t_lst[i] >= fit_windows_start[list_mass]:
                start=i
                break
        # print(start)
        for i in range(t_lst.shape[0]):
            if t_lst[i] >= (fit_windows_end[list_mass]-1):
                end=i
                break
        # print(end)
        # print(func_meff['t_lst'][list_mass][start:end])
        # print(func_meff['func_up'][list_mass][start:end])
        # print(t_lst[start:end])
        ax1.fill_between(
                    func_meff['t_lst'][list_mass][start:end],
                    func_meff['func_up'][list_mass][start:end],
                    func_meff['func_down'][list_mass][start:end],
                    alpha=0.6,
                    color=color[list_mass]) #? plot fitted function errorband
        # ax1.fill_between( range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])),
        #             np.ones_like(range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])))*(arr_fit_E[list_mass].mean - arr_fit_E[list_mass].sdev),
        #             np.ones_like(range(int(fit_windows_start[list_mass]),int(fit_windows_end[list_mass])))*(arr_fit_E[list_mass].mean + arr_fit_E[list_mass].sdev),
        #             alpha=0.6,
        #             color=color[list_mass]) #? plot fitted function errorband
    if (func_dis_particle(6,particles) or func_dis_particle(7,particles) or func_dis_particle(8,particles)):
        leg = ax1.legend(loc='lower right',
                    frameon=False,
                    fontsize=30)

        plt.grid(False)
        plt.xlabel(r'$t/$lattice',fontsize=30,labelpad = 3)	# x-axis title
        plt.ylabel(r'$am_{eff}$',fontsize=30,labelpad = 3)	# x-axis title
        #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels
        plt.gca().set( ylim=( 0.801, 0.832) )
        plt.gca().set( xlim=(5, xlimend))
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


        ## Title
        plt.title(f"2pt_c_{cfg_name}", fontsize=30,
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

        print(
            f"plot -> '{output_link}/2pt_c_{cfg_name}.png"
        )
        plt.savefig(f'{output_link}/2pt_c_{cfg_name}.png')






def plot_meff4kyon(
                arr_meff, arr_fit_E, arr_filename,func_meff, fit_windows_start,fit_windows_end,
                quark_mass,cfg_name,
                particles,xlim,
                output_link
                        ):
    # import matplotlib
    # import matplotlib.pyplot as plt
    # from matplotlib import style
    # import numpy as np
    # import gvar as gv


    def func_dis_particle(particle,particle_arr):
        delta = 0
        for i in particles:
            if (particle==i):
                delta =1
        return delta


    xlimend=int(xlim/2)
    size = [0.13,0.1,0.82,0.8]       ##left,buttom, wide ,high


    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    color=["blue","green","red","blue","green","red","blue","green","red"]

    ax1 = plt.axes(size)
#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>mass=0<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
    # mass      = 0
    list_mass = -1
    for mass in range(9):
        if (func_dis_particle(mass,particles)):
            list_mass = list_mass+1
            temp = (-int(quark_mass[list_mass]))%100
            x=np.array(range(1,xlimend))
            if temp<10:
                temp = str(0) + str(temp)
                # marker = "o"
                colorx = "red"
            elif temp<20:
                # marker = ">"
                x=x+0.1
                colorx = "green"
            else:
                # marker = "s"
                x=x+0.2
                colorx = "blue"
            label = f'$m_q={temp}$'

            temp =  (-int(quark_mass[list_mass]))%10
            if temp==0:
                marker = "o"
            elif temp==1:
                marker = ">"
            else:
                marker = "s"

            ax1.errorbar( x, [arr_meff[list_mass][i].mean for i in range(1,xlimend)],
                            yerr=[arr_meff[list_mass][i].sdev for i in range(1,xlimend)],
                            ecolor=colorx,
                            linewidth=0 ,elinewidth=3,
                            marker=marker, markersize=10,color=colorx,
                            label = f"{label}",
                            capthick=5,                         # Error cap width
                            capsize=5,                          # Error cap size
                            mew=1,
                            linestyle="none",
                            fillstyle='none'
                            )

            t_lst = func_meff['t_lst'][list_mass]
            for i in range(t_lst.shape[0]):
                if (t_lst[i] >= fit_windows_start[list_mass]):
                    start=i
                    break
            for i in range(t_lst.shape[0]):
                if t_lst[i] >= (fit_windows_end[list_mass]-1):
                    end=i
                    break
            ax1.fill_between(
                        func_meff['t_lst'][list_mass][start:end],
                        func_meff['func_up'][list_mass][start:end],
                        func_meff['func_down'][list_mass][start:end],
                        alpha=0.6,
                        color=colorx
                                ) #? plot fitted function errorband
        leg = ax1.legend(loc='lower right',
                    frameon=False,
                    fontsize=18)

    plt.grid(False)
    plt.xlabel(r'$t/$lattice',fontsize=30,labelpad = 3)	# x-axis title
    plt.ylabel(r'$m_{eff}/GeV$',fontsize=30,labelpad = 3)	# x-axis title
    #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels
    # plt.gca().set( ylim=( 0.125, 0.195) )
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
    plt.gca().set( xlim=(0, xlimend+5))

    ## Title
    plt.title(f"2pt_l_{cfg_name}", fontsize=30,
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
        f"plot -> {output_link}/2pt_kyon_{cfg_name}.png"
    )
    plt.savefig(f'{output_link}/2pt_kyon_{cfg_name}.png')


#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>mass=3<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<


