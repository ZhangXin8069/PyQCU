import matplotlib
import matplotlib.pyplot as plt
plt.switch_backend('Agg')
import numpy
import gvar
from matplotlib import style



def plot_origin_data(quark_mass_arr,joint_data_list,array_meff,func_meff,
                        chipt_data_list,
                        fit_windows_start,fit_windows_end,
                        cfg_name,output_link,
                        za,zp
    ):

    def chanl_quark(m_quark,m_pi,z):
        # for i in m_quark.shape[0]:
        z=1
        data_arr = z*numpy.sinh(m_pi)/m_pi*m_quark
        return gvar.gvar(numpy.mean(data_arr),numpy.std(data_arr))

    def chanl_f_pi(m_quark,m_pi,zwp,f_pi,z):
        z=1
        data_arr = m_pi**2/(2*z*m_quark*zwp**(0.5))*f_pi
        return gvar.gvar(numpy.mean(data_arr),numpy.std(data_arr))

    def chanl_mpi(t,m_pi,zwp):
        data_arr = zwp/(m_pi)*numpy.exp(-tlen/2*m_pi)*numpy.cosh((t-tlen/2)*m_pi)
        return gvar.gvar(numpy.mean(data_arr),numpy.std(data_arr))
    ##-------------------------------------------------------------
    print(quark_mass_arr)
    # print(joint_data_list)
    tlen = int(joint_data_list[0]["mean"].shape[0]/3)
    color=["black","lime","lightcoral","blue","green","red","blue","green","red"]
    for m in range(len(quark_mass_arr)):
        # x_plot = numpy.array(range(int(tlen/2)))
        print(tlen)
        # joint order: "pp-wp" "dtAP" "ratio_pw"
        ##---------------------------------------------------------------
        plt.figure(figsize=(20, 10), dpi=140)  # Set figure size
        ax = [0.0]*4
        fig = 0
        ax[fig] = plt.subplot(2,2,1)
        ax[fig].errorbar( range(2,int(tlen/2)), [ joint_data_list[m]["mean"][i]/4 for i in 1*tlen+numpy.array(range(2,int(tlen/2))) ],
                    yerr=[ joint_data_list[m]["cov"][i]/4 for i in 1*tlen+numpy.array(range(2,int(tlen/2))) ],
                    ecolor=color[0],
                    linewidth=0 ,elinewidth=3,
                    marker='o', markersize=10,color=color[0],
                    # label = r'$m_q=$'+quark_mass_arr[0],
                    label = 'Data',
                    capthick=5,                                                                                 # Error cap width
                    capsize=5,                                                                                  # Error cap size
                    mew=1,
                    linestyle="none",
                    fillstyle='none'
        )
        x_plot = numpy.array( range(int(fit_windows_start[m]),int(fit_windows_end[m])) )
        y_plot = chanl_quark(chipt_data_list[m].m_quark,chipt_data_list[m].m_pi,zp/za)*numpy.ones_like(x_plot)
        # print(y_plot)
        ax[fig].fill_between(
                    x_plot,
                    [a.mean+a.sdev for a in y_plot],
                    [a.mean-a.sdev for a in y_plot],
                    alpha=0.6,
                    color=color[1],
                    label="Fit"
        )                                                                                                       #? plot fitted function errorband
        leg = ax[fig].legend(loc='lower right',
                    frameon=False,
                    fontsize=15)

        plt.grid(False)
        # plt.xlabel(r'$t/$lattice',fontsize=30,labelpad = 3)	# x-axis title
        plt.ylabel(r'$\frac{ C_{\rm 2,wp}^{ A_4 P}(t-1)-C_{\rm 2,wp}^{ A_4 P}(t+1)}{4 C_{2,wp}^{PP}(t)}$',fontsize=15,labelpad = 3)	# x-axis title
        #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels
        # plt.gca().set( ylim=( 0.125, 0.195) )
        ax[fig].tick_params(axis='both',colors='black'),                                  ## Set axis colors
        ax[fig].tick_params( which='major',
            direction='in',
            width=3,length=10)                                                         ## Set major ticks
        ax[fig].minorticks_on()                                                           ## Enable minor ticks
        ax[fig].tick_params(axis="both",
            which="minor",
            direction="in",
            width=2, length=6)                                                          ## Set minor ticks
        plt.xticks(fontsize=0.01)
        plt.yticks(fontsize=15)
        ax[fig].xaxis.set_tick_params(pad=8)                                              #Distance between ticks and axes
        ax[fig].yaxis.set_tick_params(pad=8)                                              #Distance between ticks and axes
        # plt.gca().set( xlim=(0, xlimend))

        ## Title
        # plt.title(f"2pt_l_{cfg_name}", fontsize=30,
        #         color = 'black')
        #leg= ax.legend()
        # leg.get_frame().set_edgecolor('b')
        # leg.get_frame().set_linewidth(0.0)
        #plt.legend(loc='best')              #Define legend position; here it indicates upper right

        ax[fig].spines['top'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['bottom'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['right'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['left'].set_color('black')  # Set the 'spine' to black

        bwith = 4 # Border width set to 2; setting the width of box as 2
        ax[fig].spines['bottom'].set_linewidth(bwith)
        ax[fig].spines['left'].set_linewidth(bwith)
        ax[fig].spines['top'].set_linewidth(bwith)
        ax[fig].spines['right'].set_linewidth(bwith)
        #plt.grid( color = 'black',linestyle='-.',linewidth = 1)

        # ##adding text in figure
        # plt.text(8,1.14,r'$\frac{Z_q}{Z_V}$', fontsize=35, color='black')



        #------------------------------------------------------------------------------------------------------------------------------
        fig = 1
        x_plot = numpy.array(range(int(fit_windows_start[m]),int(fit_windows_end[m])))
        y_plot = chanl_f_pi(chipt_data_list[m].m_quark, chipt_data_list[m].m_pi, chipt_data_list[m].zwp,
                            chipt_data_list[m].f_pi,zp)*numpy.ones_like(x_plot)
        ax[fig] = plt.subplot(2,2,2)
        ax[fig].errorbar( range(2,int(tlen/2)), [ joint_data_list[m]["mean"][i] for i in 2*tlen+numpy.array(range(2,int(tlen/2))) ],
                    yerr=[ joint_data_list[m]["cov"][i] for i in 2*tlen+numpy.array(range(2,int(tlen/2))) ],
                    ecolor=color[0],
                    linewidth=0 ,elinewidth=3,
                    marker='o', markersize=10,color=color[0],
                    # label = r'$m_q=$'+quark_mass_arr[0],
                    capthick=5,                         # Error cap width
                    capsize=5,                          # Error cap size
                    mew=1,
                    linestyle="none",
                    fillstyle='none'
        )
        ax[fig].fill_between(
                    x_plot,
                    [a.mean+a.sdev for a in y_plot],
                    [a.mean-a.sdev for a in y_plot],
                    alpha=0.6,
                    color=color[1]
        )
        leg = ax[fig].legend(loc='lower right',
                    frameon=False,
                    fontsize=15)

        plt.grid(False)
        # plt.xlabel(r'$t/$lattice',fontsize=15,labelpad = 3)	                                # x-axis title
        plt.ylabel(r'$\sqrt{C_{2,wp}^{PP}(t) /C_{2,ww}^{PP}(t)}$',fontsize=15,labelpad = 3)	# x-axis title
        #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels
        # plt.gca().set( ylim=( 0.125, 0.195) )
        ax[fig].tick_params(axis='both',colors='black'),                                    ## Set axis colors
        ax[fig].tick_params( which='major',
            direction='in',
            width=3,length=10)                                                         ## Set major ticks
        ax[fig].minorticks_on()                                                           ## Enable minor ticks
        ax[fig].tick_params(axis="both",
            which="minor",
            direction="in",
            width=2, length=6)                                                          ## Set minor ticks
        plt.xticks(fontsize=0.01)
        plt.yticks(fontsize=10)
        ax[fig].xaxis.set_tick_params(pad=8)                                              #Distance between ticks and axes
        ax[fig].yaxis.set_tick_params(pad=8)                                              #Distance between ticks and axes
        # plt.gca().set( xlim=(0, xlimend))

        ## Title
        # plt.title(f"2pt_l_{cfg_name}", fontsize=30,
        #         color = 'black')
        #leg= ax.legend()
        # leg.get_frame().set_edgecolor('b')
        # leg.get_frame().set_linewidth(0.0)
        #plt.legend(loc='best')              #Define legend position; here it indicates upper right

        ax[fig].spines['top'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['bottom'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['right'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['left'].set_color('black')  # Set the 'spine' to black

        bwith = 4 # Border width set to 2; setting the width of box as 2
        ax[fig].spines['bottom'].set_linewidth(bwith)
        ax[fig].spines['left'].set_linewidth(bwith)
        ax[fig].spines['top'].set_linewidth(bwith)
        ax[fig].spines['right'].set_linewidth(bwith)
        #plt.grid( color = 'black',linestyle='-.',linewidth = 1)

        # ##adding text in figure
        # plt.text(8,1.14,r'$\frac{Z_q}{Z_V}$', fontsize=35, color='black')




        #----------------------------------------------------------------------------------------------------------
        fig = 2
        ax[fig] = plt.subplot(2,2,3)
        ax[fig].errorbar( range(2,int(tlen/2)), [array_meff[m][i].mean for i in range(2,int(tlen/2))],
                        yerr=[array_meff[m][i].sdev for i in range(2,int(tlen/2))],
                        ecolor=color[0],
                        linewidth=0 ,elinewidth=3,
                        marker='o', markersize=10,color=color[0],
                        # label = r'$m_q=$'+quark_mass_arr[0],
                        capthick=5,                         # Error cap width
                        capsize=5,                          # Error cap size
                        mew=1,
                        linestyle="none",
                        fillstyle='none'
        )
        print([array_meff[m][i] for i in range(2,int(tlen/2))])
        t_lst = func_meff['t_lst'][0]
        for i in range(t_lst.shape[0]):
            # print(func_meff[mass*4+0][i])
            # print(t_lst[i])
            # print(fit_windows_start[m][list_mass])
            if (t_lst[i] >= fit_windows_start[m]):
                start=i
                break
        # print(start)
        for i in range(t_lst.shape[0]):
            if t_lst[i] >= (fit_windows_end[m]-1):
                end=i
                break
        # print(end)
        # print(func_meff['t_lst'][list_mass][start:end])
        # print(func_meff['func_up'][list_mass][start:end])

        ax[fig].fill_between(
                    func_meff['t_lst'][m][start:end],
                    func_meff['func_up'][m][start:end],
                    func_meff['func_down'][m][start:end],
                    alpha=0.6,
                    color=color[1]
        )                                       #? plot fitted function errorband


        x_plot = numpy.array(range(int(fit_windows_start[m]),int(fit_windows_end[m])))
        y_plot = numpy.array(
                    [chanl_mpi(t,chipt_data_list[m].m_pi,chipt_data_list[m].zwp) for t in x_plot]
        )
        print("Effective mass:\n}",y_plot)
        plt.grid(False)
        plt.xlabel(r'$t/$lattice',fontsize=20,labelpad = 3)	        	            # x-axis title
        plt.ylabel(r'$am_{eff}$',fontsize=20,labelpad = 3)	                    #   x-axis title
        #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels
        # plt.gca().set( ylim=( 0.125, 0.195) )
        ax[fig].tick_params(axis='both',colors='black'),                                  ## Set axis colors
        ax[fig].tick_params( which='major',
            direction='in',
            width=3,length=10)                                                         ## Set major ticks
        ax[fig].minorticks_on()                                                           ## Enable minor ticks
        ax[fig].tick_params(
                axis="both",
                which="minor",
                direction="in",
                width=2, length=6
        )                                                          ## Set minor ticks
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15)
        ax[fig].xaxis.set_tick_params(pad=8)                                              #Distance between ticks and axes
        ax[fig].yaxis.set_tick_params(pad=8)                                              #Distance between ticks and axes
        # plt.gca().set( xlim=(0, xlimend))
        # ax[fig].set( ylim=(0.06, 0.08) )

        ax[fig].spines['top'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['bottom'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['right'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['left'].set_color('black')  # Set the 'spine' to black

        bwith = 4 # Border width set to 2; setting the width of box as 2
        ax[fig].spines['bottom'].set_linewidth(bwith)
        ax[fig].spines['left'].set_linewidth(bwith)
        ax[fig].spines['top'].set_linewidth(bwith)
        ax[fig].spines['right'].set_linewidth(bwith)
        #plt.grid( color = 'black',linestyle='-.',linewidth = 1)

        # ##adding text in figure
        # plt.text(8,1.14,r'$\frac{Z_q}{Z_V}$', fontsize=35, color='black')

        ##-----------------------------------------------------------------------------------------------------
        fig = 3
        ax[fig] = plt.subplot(2,2,4)
        ax[fig].errorbar( range(2,int(tlen/2)),
                    [ joint_data_list[m]["mean"][i] for i in 0*tlen+numpy.array(range(2,int(tlen/2))) ],
                    yerr=[ joint_data_list[m]["cov"][i] for i in 0*tlen+numpy.array(range(2,int(tlen/2))) ],
                    ecolor=color[0],
                    linewidth=0 ,elinewidth=3,
                    marker='o', markersize=10,color=color[0],
                    # label = r'$m_q=$'+quark_mass_arr[0],
                    capthick=5,                         # Error cap width
                    capsize=5,                          # Error cap size
                    mew=1,
                    linestyle="none",
                    fillstyle='none'
        )
        # print([ joint_data_list[m]["mean"][i] for i in 0*tlen+numpy.array(range(2,int(tlen/2))) ])
        # print([ joint_data_list[m]["cov"][i] for i in 0*tlen+numpy.array(range(2,int(tlen/2))) ])
        ax[fig].fill_between(
                    x_plot,
                    [a.mean+a.sdev for a in y_plot],
                    [a.mean-a.sdev for a in y_plot],
                    alpha=0.6,
                    color=color[1]
        )
        plt.grid(False)
        plt.xlabel(r'$t/a$',fontsize=20,labelpad = 3)	# x-axis title
        plt.ylabel(r'$C_{2,wp}^{PP}$',fontsize=20,labelpad = 3)	# x-axis title
        #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels
        # plt.gca().set( ylim=( 0.125, 0.195) )
        ax[fig].tick_params(axis='both',colors='black'),                                  ## Set axis colors
        ax[fig].tick_params( which='major',
            direction='in',
            width=3,length=10)                                                         ## Set major ticks
        ax[fig].minorticks_on()                                                           ## Enable minor ticks
        ax[fig].tick_params(axis="both",
            which="minor",
            direction="in",
            width=2, length=6)                                                          ## Set minor ticks
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15)
        ax[fig].xaxis.set_tick_params(pad=8)                                              #Distance between ticks and axes
        ax[fig].yaxis.set_tick_params(pad=8)                                              #Distance between ticks and axes
        # plt.gca().set( xlim=(0, xlimend))

        ## Title
        # plt.title(f"2pt_l_{cfg_name}", fontsize=30,
        #         color = 'black')
        #leg= ax.legend()
        # leg.get_frame().set_edgecolor('b')
        # leg.get_frame().set_linewidth(0.0)
        #plt.legend(loc='best')              #Define legend position; here it indicates upper right

        ax[fig].spines['top'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['bottom'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['right'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['left'].set_color('black')  # Set the 'spine' to black

        bwith = 4 # Border width set to 2; setting the width of box as 2
        ax[fig].spines['bottom'].set_linewidth(bwith)
        ax[fig].spines['left'].set_linewidth(bwith)
        ax[fig].spines['top'].set_linewidth(bwith)
        ax[fig].spines['right'].set_linewidth(bwith)
        #plt.grid( color = 'black',linestyle='-.',linewidth = 1)

        # ##adding text in figure
        # plt.text(8,1.14,r'$\frac{Z_q}{Z_V}$', fontsize=35, color='black')
        plt.subplots_adjust(wspace=0.2, hspace=0)    # wspace horizontal spacing between subplots; hspace is the vertical distance between subplots; left is the position within the figure
        plt.semilogy()



        # plt.suptitle(f'joint data: m{quark_mass_arr[m]}({cfg_name})',fontsize=30)
        plt.savefig(f'{output_link}/m_p_{quark_mass_arr[m]}/joint_data_m{quark_mass_arr[m]}.png')
        print(f'plot joint data to ---->> {output_link}/m_p_{quark_mass_arr[m]}/joint_data_m{quark_mass_arr[m]}.png')
        del ax
    return 0


def plot_origin_data_cap(
        quark_mass_arr,joint_data_list,array_meff,func_meff,
        chipt_data_list,
        fit_windows_start,fit_windows_end,
        cfg_name,output_link,
        za,zp
    ):

    def chanl_quark(m_quark,m_pi,z):
        # for i in m_quark.shape[0]:
        z=1
        data_arr = z*numpy.sinh(m_pi)/m_pi*m_quark
        return gvar.gvar(numpy.mean(data_arr),numpy.std(data_arr))

    def chanl_f_pi(m_quark,m_pi,zwp,f_pi,z):
        z=1
        data_arr = m_pi**2/(2*z*m_quark*zwp**(0.5))*f_pi
        return gvar.gvar(numpy.mean(data_arr),numpy.std(data_arr))

    def chanl_mpi(t,m_pi,zwp):
        data_arr = zwp/(m_pi)*numpy.exp(-tlen/2*m_pi)*numpy.cosh((t-tlen/2)*m_pi)
        return gvar.gvar(numpy.mean(data_arr),numpy.std(data_arr))
    ##-------------------------------------------------------------
    print(quark_mass_arr)
    # print(joint_data_list)
    tlen = int(joint_data_list[0][0]["mean"].shape[0]/3)
    color=["blue","green","red","blue","green","red","blue","green","red"]
    color_arr = ["red","blue"]
    # for m in range(len(quark_mass_arr[0])):
    for m in range(1):
        # x_plot = numpy.array(range(int(tlen/2)))
        print(tlen)
        # joint order: "pp-wp" "dtAP" "ratio_pw"
        ##---------------------------------------------------------------
        plt.figure(figsize=(20, 10), dpi=140)  # Set figure size
        ax = [0.0]*4
        fig = 0
        ax[fig] = plt.subplot(2,2,1)

        for xxx in range(2):
            if xxx == 0:
                labelx = "Data_new"
            else:
                labelx = "Data_old"
            ax[fig].errorbar( range(2,int(tlen/2)), [ joint_data_list[xxx][m]["mean"][i]/4 for i in 1*tlen+numpy.array(range(2,int(tlen/2))) ],
                        yerr=[ joint_data_list[xxx][m]["cov"][i]/4 for i in 1*tlen+numpy.array(range(2,int(tlen/2))) ],
                        ecolor=color_arr[xxx],
                        linewidth=0 ,elinewidth=3,
                        marker='o', markersize=10,color=color_arr[xxx],
                        # label = r'$m_q=$'+quark_mass_arr[0],
                        label = labelx,
                        capthick=5,                                                                                 # Error cap width
                        capsize=5,                                                                                  # Error cap size
                        mew=1,
                        linestyle="none",
                        fillstyle='none'
            )

            if xxx == 0:
                labelx = "Fit_new"
            else:
                labelx = "Fit_old"
            x_plot = numpy.array( range(int(fit_windows_start[xxx][m]),int(fit_windows_end[xxx][m])) )
            y_plot = chanl_quark( chipt_data_list[xxx][m].m_quark, chipt_data_list[xxx][m].m_pi,zp/za )*numpy.ones_like(x_plot)
            ax[fig].fill_between(
                        x_plot,
                        [a.mean+a.sdev for a in y_plot],
                        [a.mean-a.sdev for a in y_plot],
                        alpha=0.8,
                        color=color_arr[xxx],
                        label=labelx
            )
                                                                                                                   #? plot fitted function errorband
            leg = ax[fig].legend(loc='lower right',
                        frameon=False,
                        fontsize=15)

        plt.grid(False)
        # plt.xlabel(r'$t/$lattice',fontsize=30,labelpad = 3)	# x-axis title
        plt.ylabel(r'$\frac{ C_{\rm 2,wp}^{ A_4 P}(t-1)-C_{\rm 2,wp}^{ A_4 P}(t+1)}{4 C_{2,wp}^{PP}(t)}$',fontsize=15,labelpad = 3)	# x-axis title
        #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels
        # plt.gca().set( ylim=( 0.125, 0.195) )
        ax[fig].tick_params(axis='both',colors='black'),                                  ## Set axis colors
        ax[fig].tick_params( which='major',
            direction='in',
            width=3,length=10)                                                         ## Set major ticks
        ax[fig].minorticks_on()                                                           ## Enable minor ticks
        ax[fig].tick_params(axis="both",
            which="minor",
            direction="in",
            width=2, length=6)                                                          ## Set minor ticks
        plt.xticks(fontsize=0.01)
        plt.yticks(fontsize=15)
        ax[fig].xaxis.set_tick_params(pad=8)                                              #Distance between ticks and axes
        ax[fig].yaxis.set_tick_params(pad=8)                                              #Distance between ticks and axes
        # plt.gca().set( xlim=(0, xlimend))

        ## Title
        # plt.title(f"2pt_l_{cfg_name}", fontsize=30,
        #         color = 'black')
        #leg= ax.legend()
        # leg.get_frame().set_edgecolor('b')
        # leg.get_frame().set_linewidth(0.0)
        #plt.legend(loc='best')              #Define legend position; here it indicates upper right

        ax[fig].spines['top'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['bottom'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['right'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['left'].set_color('black')  # Set the 'spine' to black

        bwith = 4 # Border width set to 2; setting the width of box as 2
        ax[fig].spines['bottom'].set_linewidth(bwith)
        ax[fig].spines['left'].set_linewidth(bwith)
        ax[fig].spines['top'].set_linewidth(bwith)
        ax[fig].spines['right'].set_linewidth(bwith)
        #plt.grid( color = 'black',linestyle='-.',linewidth = 1)

        # ##adding text in figure
        # plt.text(8,1.14,r'$\frac{Z_q}{Z_V}$', fontsize=35, color='black')



        #------------------------------------------------------------------------------------------------------------------------------
        fig = 1
        ax[fig] = plt.subplot(2,2,2)
        for xxx in range(2):
            x_plot = numpy.array(range(int(fit_windows_start[xxx][m]),int(fit_windows_end[xxx][m])))
            y_plot = chanl_f_pi(chipt_data_list[xxx][m].m_quark, chipt_data_list[xxx][m].m_pi, chipt_data_list[xxx][m].zwp,
                                chipt_data_list[xxx][m].f_pi,zp)*numpy.ones_like(x_plot)

            ax[fig].errorbar( range(2,int(tlen/2)), [ joint_data_list[xxx][m]["mean"][i] for i in 2*tlen+numpy.array(range(2,int(tlen/2))) ],
                        yerr=[ joint_data_list[xxx][m]["cov"][i] for i in 2*tlen+numpy.array(range(2,int(tlen/2))) ],
                        ecolor=color_arr[xxx],
                        linewidth=0 ,elinewidth=3,
                        marker='o', markersize=10,color=color_arr[xxx],
                        # label = r'$m_q=$'+quark_mass_arr[0],
                        capthick=5,                         # Error cap width
                        capsize=5,                          # Error cap size
                        mew=1,
                        linestyle="none",
                        fillstyle='none'
            )
            ax[fig].fill_between(
                        x_plot,
                        [a.mean+a.sdev for a in y_plot],
                        [a.mean-a.sdev for a in y_plot],
                        alpha=0.8,
                        color=color_arr[xxx]
            )
        leg = ax[fig].legend(loc='lower right',
                    frameon=False,
                    fontsize=15)

        plt.grid(False)
        # plt.xlabel(r'$t/$lattice',fontsize=15,labelpad = 3)	                                # x-axis title
        plt.ylabel(r'$\sqrt{C_{2,wp}^{PP}(t) /C_{2,ww}^{PP}(t)}$',fontsize=15,labelpad = 3)	# x-axis title
        #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels
        # plt.gca().set( ylim=( 0.125, 0.195) )
        ax[fig].tick_params(axis='both',colors='black'),                                    ## Set axis colors
        ax[fig].tick_params( which='major',
            direction='in',
            width=3,length=10)                                                         ## Set major ticks
        ax[fig].minorticks_on()                                                           ## Enable minor ticks
        ax[fig].tick_params(axis="both",
            which="minor",
            direction="in",
            width=2, length=6)                                                          ## Set minor ticks
        plt.xticks(fontsize=0.01)
        plt.yticks(fontsize=10)
        ax[fig].xaxis.set_tick_params(pad=8)                                              #Distance between ticks and axes
        ax[fig].yaxis.set_tick_params(pad=8)                                              #Distance between ticks and axes
        # plt.gca().set( xlim=(0, xlimend))

        ## Title
        # plt.title(f"2pt_l_{cfg_name}", fontsize=30,
        #         color = 'black')
        #leg= ax.legend()
        # leg.get_frame().set_edgecolor('b')
        # leg.get_frame().set_linewidth(0.0)
        #plt.legend(loc='best')              #Define legend position; here it indicates upper right

        ax[fig].spines['top'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['bottom'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['right'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['left'].set_color('black')  # Set the 'spine' to black

        bwith = 4 # Border width set to 2; setting the width of box as 2
        ax[fig].spines['bottom'].set_linewidth(bwith)
        ax[fig].spines['left'].set_linewidth(bwith)
        ax[fig].spines['top'].set_linewidth(bwith)
        ax[fig].spines['right'].set_linewidth(bwith)
        #plt.grid( color = 'black',linestyle='-.',linewidth = 1)

        # ##adding text in figure
        # plt.text(8,1.14,r'$\frac{Z_q}{Z_V}$', fontsize=35, color='black')




        #----------------------------------------------------------------------------------------------------------
        fig = 2
        ax[fig] = plt.subplot(2,2,3)
        for xxx in range(2):
            ax[fig].errorbar( range(2,int(tlen/2)), [array_meff[xxx][m][i].mean for i in range(2,int(tlen/2))],
                            yerr=[array_meff[xxx][m][i].sdev for i in range(2,int(tlen/2))],
                            ecolor=color_arr[xxx],
                            linewidth=0 ,elinewidth=3,
                            marker='o', markersize=10,color=color_arr[xxx],
                            # label = r'$m_q=$'+quark_mass_arr[0],
                            capthick=5,                         # Error cap width
                            capsize=5,                          # Error cap size
                            mew=1,
                            linestyle="none",
                            fillstyle='none'
            )

            t_lst = func_meff[xxx]['t_lst'][0]
            for i in range(t_lst.shape[0]):
                # print(func_meff[mass*4+0][i])
                # print(t_lst[i])
                # print(fit_windows_start[m][list_mass])
                if (t_lst[i] >= fit_windows_start[xxx][m]):
                    start=i
                    break
            # print(start)
            for i in range(t_lst.shape[0]):
                if t_lst[i] >= (fit_windows_end[xxx][m]-1):
                    end=i
                    break
            # print(end)
            # print(func_meff['t_lst'][list_mass][start:end])
            # print(func_meff['func_up'][list_mass][start:end])

            ax[fig].fill_between(
                        func_meff[xxx]['t_lst'][m][start:end],
                        func_meff[xxx]['func_up'][m][start:end],
                        func_meff[xxx]['func_down'][m][start:end],
                        alpha=0.8,
                        color=color_arr[xxx]
            )                                       #? plot fitted function errorband


            x_plot = numpy.array(range(int(fit_windows_start[xxx][m]),int(fit_windows_end[xxx][m])))
            y_plot = numpy.array(
                        [chanl_mpi(t,chipt_data_list[xxx][m].m_pi,chipt_data_list[xxx][m].zwp) for t in x_plot]
            )
        print("Effective mass:\n}",y_plot)
        plt.grid(False)
        plt.xlabel(r'$t/a$',fontsize=20,labelpad = 3)	        	            # x-axis title
        plt.ylabel(r'$am_{eff}$',fontsize=20,labelpad = 3)	                    #   x-axis title
        #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels
        # plt.gca().set( ylim=( 0.08, 0.1) )
        ax[fig].tick_params(axis='both',colors='black'),                                  ## Set axis colors
        ax[fig].tick_params( which='major',
            direction='in',
            width=3,length=10)                                                         ## Set major ticks
        ax[fig].minorticks_on()                                                           ## Enable minor ticks
        ax[fig].tick_params(
                axis="both",
                which="minor",
                direction="in",
                width=2, length=6
        )                                                          ## Set minor ticks
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15)
        ax[fig].xaxis.set_tick_params(pad=8)                                              #Distance between ticks and axes
        ax[fig].yaxis.set_tick_params(pad=8)                                              #Distance between ticks and axes
        # plt.gca().set( xlim=(0, xlimend))
        plt.gca().set( ylim=(0.125, 0.145))

        ax[fig].spines['top'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['bottom'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['right'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['left'].set_color('black')  # Set the 'spine' to black

        bwith = 4 # Border width set to 2; setting the width of box as 2
        ax[fig].spines['bottom'].set_linewidth(bwith)
        ax[fig].spines['left'].set_linewidth(bwith)
        ax[fig].spines['top'].set_linewidth(bwith)
        ax[fig].spines['right'].set_linewidth(bwith)
        #plt.grid( color = 'black',linestyle='-.',linewidth = 1)

        # ##adding text in figure
        # plt.text(8,1.14,r'$\frac{Z_q}{Z_V}$', fontsize=35, color='black')

        ##-----------------------------------------------------------------------------------------------------
        fig = 3
        ax[fig] = plt.subplot(2,2,4)
        for xxx in range(2):
            ax[fig].errorbar( range(2,int(tlen/2)),
                        [ joint_data_list[xxx][m]["mean"][i] for i in 0*tlen+numpy.array(range(2,int(tlen/2))) ],
                        yerr=[ joint_data_list[xxx][m]["cov"][i] for i in 0*tlen+numpy.array(range(2,int(tlen/2))) ],
                        ecolor=color_arr[xxx],
                        linewidth=0 ,elinewidth=3,
                        marker='o', markersize=10,color=color_arr[xxx],
                        # label = r'$m_q=$'+quark_mass_arr[0],
                        capthick=5,                         # Error cap width
                        capsize=5,                          # Error cap size
                        mew=1,
                        linestyle="none",
                        fillstyle='none'
            )
            x_plot = numpy.array(range(int(fit_windows_start[xxx][m]),int(fit_windows_end[xxx][m])))
            y_plot = numpy.array(
                        [chanl_mpi(t,chipt_data_list[xxx][m].m_pi,chipt_data_list[xxx][m].zwp) for t in x_plot]
            )
            ax[fig].fill_between(
                        x_plot,
                        [a.mean+a.sdev for a in y_plot],
                        [a.mean-a.sdev for a in y_plot],
                        alpha=0.6,
                        color=color_arr[xxx]
            )
        plt.grid(False)
        plt.xlabel(r'$t/(a)$',fontsize=20,labelpad = 3)	# x-axis title
        plt.ylabel(r'$C_{2,wp}^{PP}$',fontsize=20,labelpad = 3)	# x-axis title
        #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels
        # plt.gca().set( ylim=( 0.125, 0.195) )
        ax[fig].tick_params(axis='both',colors='black'),                                  ## Set axis colors
        ax[fig].tick_params( which='major',
            direction='in',
            width=3,length=10)                                                         ## Set major ticks
        ax[fig].minorticks_on()                                                           ## Enable minor ticks
        ax[fig].tick_params(axis="both",
            which="minor",
            direction="in",
            width=2, length=6)                                                          ## Set minor ticks
        plt.xticks(fontsize=15)
        plt.yticks(fontsize=15)
        ax[fig].xaxis.set_tick_params(pad=8)                                              #Distance between ticks and axes
        ax[fig].yaxis.set_tick_params(pad=8)                                              #Distance between ticks and axes
        # plt.gca().set( xlim=(0, xlimend))

        ## Title
        # plt.title(f"2pt_l_{cfg_name}", fontsize=30,
        #         color = 'black')
        #leg= ax.legend()
        # leg.get_frame().set_edgecolor('b')
        # leg.get_frame().set_linewidth(0.0)
        #plt.legend(loc='best')              #Define legend position; here it indicates upper right

        ax[fig].spines['top'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['bottom'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['right'].set_color('black')  # Set the 'spine' to black
        ax[fig].spines['left'].set_color('black')  # Set the 'spine' to black

        bwith = 4 # Border width set to 2; setting the width of box as 2
        ax[fig].spines['bottom'].set_linewidth(bwith)
        ax[fig].spines['left'].set_linewidth(bwith)
        ax[fig].spines['top'].set_linewidth(bwith)
        ax[fig].spines['right'].set_linewidth(bwith)
        #plt.grid( color = 'black',linestyle='-.',linewidth = 1)

        # ##adding text in figure
        # plt.text(8,1.14,r'$\frac{Z_q}{Z_V}$', fontsize=35, color='black')
        plt.subplots_adjust(wspace=0.2, hspace=0)    # wspace horizontal spacing between subplots; hspace is the vertical distance between subplots; left is the position within the figure
        plt.semilogy()



        # plt.suptitle(f'joint data: m{quark_mass_arr[m]}({cfg_name})',fontsize=30)
        plt.savefig(f'{output_link}/m_p_{quark_mass_arr[m]}/joint_data_m{quark_mass_arr[m]}.png')
        # plt.savefig(f'./origin_data_cap_C05P30S_{m}.png')
        print(f'plot joint data to ---->> {output_link}/m_p_{quark_mass_arr[m]}/joint_data_m{quark_mass_arr[m]}.png')
        del ax
    return 0

