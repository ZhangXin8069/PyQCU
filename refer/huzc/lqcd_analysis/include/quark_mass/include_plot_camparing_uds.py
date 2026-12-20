import numpy,gvar,pickle

def plot_camp_l():
    import numpy as np,numpy
    import gvar as gv,gvar
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import style
    import pickle


    usd=pickle.load(open("/public/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/RI-MOM/m_udsl_boots.pickle","rb"))
    print(gvar.gvar(np.mean(usd['l']), np.std(usd['l'])) )
    s = 1000*gvar.gvar(np.mean(usd['l']), np.std(usd['l']))


    data_s_2p1=[
        ["FLAG 2021",           3.381,0.040,0.040,0,0],
        # ["$\chi$QCD 23",        3.667,0.059,0.059,0,0],
        # ["CLQCD 23",            s.mean,s.sdev,s.sdev,0,0],
        ["CLQCD 23",            3.571,0.09,0.09,0.13,0.13],
        ["ALPHA 19",            3.54,0.12,0.12,0.09,0.09],             ##["name" s_mean, sta_err1,sta_err2,sys_err1,sys_err2]
        # ["Maezawa 16",      92.0, 1.7, 1.7, 1.7,  1.7],
        ["RBC/UKQCD 14B",       3.31,0.04,0.04,0.04,0.04],
        ["RBC/UKQCD 12",        3.37,0.09,0.07,0.023,0.023],
        # ["PACS-CS 12",      83.60,0.58,0.58,2.23, 2.23],
        ["Laiho 11",            3.31, 0.07, 0.07,0.23,0.23 ] ,
        ["BMW 10A, 10B",        3.469,0.047,0.047,0.048,0.048],
        # ["PACS-CS 10",      86.7, 2.3, 2.3, 2.3, 2.3],
        ["MILC 10A",            3.19,0.04,0.04,0.17,0.17],
        # ["HPQCD 10",            92.2, 1.3, 1.3, 0  , 0  ],
        ["RBC/UKQCD 10A",       3.59,0.13,0.13,0.16,0.16],
        # ["Blum 10",         97.6, 2.9, 2.9, 5.5, 5.5],
        # ["PACS-CS 09",      92.75,0.58,0.58,0.95,0.95],
        # ["HPQCD 09A",       92.4, 1.5, 1.5, 0,    0],
        ["MILC 09A",            3.25,0.01,0.01,0.17,0.17],
        ["MILC 09",             3.2,0.1,0.1,0.2,0.2],
        ["HPQCD 05",            3.2,0.2,0.2,0.2,0.2]
    ]

    data_s_2p1p1 = [
        ["FLAG 2021",        3.410,0.043,0.043,0,0],
        ["ETM 21A",          3.636,0.066,0.066,0.060,0.057],
        # ["HPQCD 18",         ],
        ["FNAL/MILC/TUMQCD 18", 3.404,0.014,0.014,0.021,0.021],
        # ["HPQCD 14A",           ],
        ["ETM 14",           3.70,0.13,0.13,0.11,0.11]
    ]

    size = [0.13,0.1,0.82,0.8]       ##left,buttom, wide ,high
    plt.figure(figsize=(10, 10), dpi=140)  # Set figure size
    ax = plt.axes(size)

    def plot_point(list_data,y,color,fillstyle):
        err_up  = list_data[2]
        err_low = list_data[3]
        ax.errorbar(
            list_data[1], y, xerr=[[err_low],[err_up]],
            fmt='o',markersize=12,
            capsize=4,capthick=3,
            color=color,
            fillstyle=fillstyle
        )

        err_up  = (list_data[2]**2+list_data[4]**2)**(0.5)
        err_low = (list_data[3]**2+list_data[5]**2)**(0.5)
        ax.errorbar(
            list_data[1], y, xerr=[[err_low],[err_up]],
            fmt='o',
            elinewidth=3,markersize=12,
            capsize=6,capthick=3,
            color=color,fillstyle=fillstyle)

        ax.text(
                4,y-0.003,rf"{list_data[0]}",
            fontdict={'size':'15','color':'Black'}
        )

    y=1
    for i in range(len(data_s_2p1p1)):
        if data_s_2p1p1[i][0]=="FLAG 2021":
            plot_point(list_data=data_s_2p1p1[i],y=y,color="black",fillstyle="none")
            y=y-0.01
        else:
            plot_point(list_data=data_s_2p1p1[i],y=y,color="green",fillstyle="none")
        y=y-0.01
    y_split0 = y+0.005
    ax.fill_betweenx(
            np.linspace(1.1,y_split0,100),
            (data_s_2p1p1[0][1]+data_s_2p1p1[0][2])*np.ones(100),
            (data_s_2p1p1[0][1]-data_s_2p1p1[0][3])*np.ones(100),
            alpha=0.5,
            color="gray",
    )


    ax.plot(
        np.linspace(0.0,10,100),[y_split0 for i in range(100)], color='black',
        linewidth=3,linestyle="-",
    )

    for i in range(len(data_s_2p1)):
        if data_s_2p1[i][0]=="FLAG 2021":
            plot_point(list_data=data_s_2p1[i],y=y,color="black",fillstyle="none")
            y=y-0.01
        elif data_s_2p1[i][0]=="CLQCD 23" or data_s_2p1[i][0]=="$\chi$QCD 23":
            plot_point(list_data=data_s_2p1[i],y=y,color="red",fillstyle="full")
            if data_s_2p1[i][0]=="CLQCD 23":
                y=y-0.01
        else:
            plot_point(list_data=data_s_2p1[i],y=y,color="green",fillstyle="none")
        y=y-0.01
    y_split1 = y+0.005
    ax.fill_betweenx(
            np.linspace(y_split1-0.005,y_split0,100),
            (data_s_2p1[0][1]+data_s_2p1[0][2])*np.ones(100),
            (data_s_2p1[0][1]-data_s_2p1[0][3])*np.ones(100),
            alpha=0.5,
            color="gray",
    )


    plt.text(
        2.7,0.95,r"$\bf{N_f=2+1+1}$",
        rotation=90,
        color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    )
    plt.text(
        2.7,0.85,r"$\bf{N_f=2+1}$",
        rotation=90,
        color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    )
    # plt.text(
    #                 0.98,0.1,r"$\bf{N_f=2}$",
    #                 rotation=90,
    #                 color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    #                 )

    plt.grid(False)
    # plt.xlabel(r'$F_\pi/F$',fontsize=30,labelpad = 3)	# x-axis title
    # plt.ylabel(r'',fontsize=30,labelpad = 3)	# x-axis title
    #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels

    ax.tick_params(axis='both',colors='black'), ## Set axis colors
    ax.tick_params( which='major',
        direction='in',
        width=3,length=10,) ## Set major ticks
    ax.minorticks_on()    ## Enable minor ticks
    ax.tick_params(axis="both",
        which="minor",
        direction="in",
        width=2, length=6)## Set minor ticks
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=0)
    # plt.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    plt.gca().set( xlim=(2.8,4.5))
    plt.gca().set( ylim=(y_split1-0.005, 1.005))

    ## Title
    plt.title(r"$m_{ud}({\rm MeV})$", fontsize=40,
            color = 'black')
    #leg= ax.legend()
    # leg.get_frame().set_edgecolor('b')
    # leg.get_frame().set_linewidth(0.0)
    #plt.legend(loc='best')              #Define legend position; here it indicates upper right

    ax.spines['top'].set_color('black')  # Set the 'spine' to black
    ax.spines['bottom'].set_color('black')  # Set the 'spine' to black
    ax.spines['right'].set_color('black')  # Set the 'spine' to black
    ax.spines['left'].set_color('black')  # Set the 'spine' to black

    bwith = 4 # Border width set to 2; setting the width of box as 2
    ax.spines['bottom'].set_linewidth(bwith)
    ax.spines['left'].set_linewidth(bwith)
    ax.spines['top'].set_linewidth(bwith)
    ax.spines['right'].set_linewidth(bwith)
    plt.savefig(f'/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_mass_l.png')
    plt.savefig(f'/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_mass_l.pdf')
    print("plot camparing S mass to /home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_mass_l.png")



def plot_camp_s():
    import numpy as np,numpy
    import gvar as gv,gvar
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import style
    import pickle


    usd=pickle.load(open("/public/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/RI-MOM/m_udsl_boots.pickle","rb"))
    print(gvar.gvar(np.mean(usd['s']), np.std(usd['s'])) )
    s = 1000*gvar.gvar(np.mean(usd['s']), np.std(usd['s']))
    s=gvar.gvar("97.8(3.0)")

    data_s_2p1=[
        ["FLAG 2021",        92.2, 1.0, 1.0, 0 ,   0],
        # ["$\chi$QCD 23",      101.8, 1.5, 1.5, 0 ,   0],
        # ["CLQCD 23",           s.mean,s.sdev,s.sdev,0,0],
        ["CLQCD 23",        97.8,2.1,2.1,4.0,4.0],
        ["ALPHA 19",        95.7, 2.5, 2.5, 2.4,  2.4],             ##["name" s_mean, sta_err1,sta_err2,sys_err1,sys_err2]
        # ["Maezawa 16",      92.0, 1.7, 1.7, 1.7,  1.7],
        ["RBC/UKQCD 14B",   90.3, 0.9, 0.9, 1.0,  1.0],
        ["RBC/UKQCD 12",    92.3, 1.9, 1.9, 1.3,  1.3],
        # ["PACS-CS 12",      83.60,0.58,0.58,2.23, 2.23],
        ["Laiho 11",        94.2, 1.4, 1.4, 5.7,  5.7],
        ["BMW 10A, 10B",    95.5, 1.1, 1.1, 1.5, 1.5,],
        # ["PACS-CS 10",      86.7, 2.3, 2.3, 2.3, 2.3],
        ["HPQCD 10",        92.2, 1.3, 1.3, 0  , 0  ],
        ["RBC/UKQCD 10A",   96.2, 1.6, 1.6, 2.1, 2.1],
        # ["Blum 10",         97.6, 2.9, 2.9, 5.5, 5.5],
        # ["PACS-CS 09",      92.75,0.58,0.58,0.95,0.95],
        ["HPQCD 09A",       92.4, 1.5, 1.5, 0,    0],
        ["MILC 09A",        89.0, 0.2, 0.2,4.78, 4.78],
    ]

    data_s_2p1p1 = [
        ["FLAG 2021",        93.40,0.57,0.57, 0 ,   0],
        ["ETM 21A",         98.7,  2.4, 2.4,4.0,3.2],
        ["HPQCD",           94.96, 0.96, 0.96,0,0],
        ["FNAL/MILC/TUMQCD 18", 92.52,0.40,0.40,0.56,0.56],
        ["HPQCD 14A",       93.7,  0.8, 0.8, 0,    0],
        ["ETM 14",          99.6,  3.6, 3.6, 2.3,2.3]
    ]

    size = [0.13,0.1,0.82,0.8]       ##left,buttom, wide ,high
    plt.figure(figsize=(10, 10), dpi=140)  # Set figure size
    ax = plt.axes(size)

    def plot_point(list_data,y,color,fillstyle):
        err_up  = list_data[2]
        err_low = list_data[3]
        ax.errorbar(
            list_data[1], y, xerr=[[err_low],[err_up]],
            fmt='o',markersize=12,
            capsize=4,capthick=3,
            color=color,
            fillstyle=fillstyle
        )

        err_up  = (list_data[2]**2+list_data[4]**2)**(0.5)
        err_low = (list_data[3]**2+list_data[5]**2)**(0.5)
        ax.errorbar(
            list_data[1], y, xerr=[[err_low],[err_up]],
            fmt='o',
            elinewidth=3,markersize=12,
            capsize=6,capthick=3,
            color=color,fillstyle=fillstyle)

        ax.text(
                107,y-0.003,rf"{list_data[0]}",
            fontdict={'size':'15','color':'Black'}
        )

    y=1
    for i in range(len(data_s_2p1p1)):
        if data_s_2p1p1[i][0]=="FLAG 2021":
            plot_point(list_data=data_s_2p1p1[i],y=y,color="black",fillstyle="none")
            y=y-0.01
        else:
            plot_point(list_data=data_s_2p1p1[i],y=y,color="green",fillstyle="none")
        y=y-0.01
    y_split0 = y+0.005
    ax.fill_betweenx(
            np.linspace(1.1,y_split0,100),
            (data_s_2p1p1[0][1]+data_s_2p1p1[0][2])*np.ones(100),
            (data_s_2p1p1[0][1]-data_s_2p1p1[0][3])*np.ones(100),
            alpha=0.5,
            color="gray",
    )


    ax.plot(
        np.linspace(70,150,100),[y_split0 for i in range(100)], color='black',
        linewidth=3,linestyle="-",
    )

    for i in range(len(data_s_2p1)):
        if data_s_2p1[i][0]=="FLAG 2021":
            plot_point(list_data=data_s_2p1[i],y=y,color="black",fillstyle="none")
            y=y-0.01
        elif data_s_2p1[i][0]=="CLQCD 23" or data_s_2p1[i][0]=="$\chi$QCD 23":
            plot_point(list_data=data_s_2p1[i],y=y,color="red",fillstyle="full")
            if data_s_2p1[i][0]=="CLQCD 23":
                y=y-0.01
        else:
            plot_point(list_data=data_s_2p1[i],y=y,color="green",fillstyle="none")
        y=y-0.01
    y_split1 = y+0.005
    ax.fill_betweenx(
            np.linspace(y_split1-0.005,y_split0,100),
            (data_s_2p1[0][1]+data_s_2p1[0][2])*np.ones(100),
            (data_s_2p1[0][1]-data_s_2p1[0][3])*np.ones(100),
            alpha=0.5,
            color="gray",
    )


    plt.text(
        85,0.95,r"$\bf{N_f=2+1+1}$",
        rotation=90,
        color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    )
    plt.text(
        85,0.85,r"$\bf{N_f=2+1}$",
        rotation=90,
        color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    )
    # plt.text(
    #                 0.98,0.1,r"$\bf{N_f=2}$",
    #                 rotation=90,
    #                 color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    #                 )

    plt.grid(False)
    # plt.xlabel(r'$F_\pi/F$',fontsize=30,labelpad = 3)	# x-axis title
    # plt.ylabel(r'',fontsize=30,labelpad = 3)	# x-axis title
    #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels

    ax.tick_params(axis='both',colors='black'), ## Set axis colors
    ax.tick_params( which='major',
        direction='in',
        width=3,length=10,) ## Set major ticks
    ax.minorticks_on()    ## Enable minor ticks
    ax.tick_params(axis="both",
        which="minor",
        direction="in",
        width=2, length=6)## Set minor ticks
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=0)
    # plt.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    plt.gca().set( xlim=(87,120))
    plt.gca().set( ylim=(y_split1-0.005, 1.005))

    ## Title
    plt.title(r"$m_s({\rm MeV})$", fontsize=40,
            color = 'black')
    #leg= ax.legend()
    # leg.get_frame().set_edgecolor('b')
    # leg.get_frame().set_linewidth(0.0)
    #plt.legend(loc='best')              #Define legend position; here it indicates upper right

    ax.spines['top'].set_color('black')  # Set the 'spine' to black
    ax.spines['bottom'].set_color('black')  # Set the 'spine' to black
    ax.spines['right'].set_color('black')  # Set the 'spine' to black
    ax.spines['left'].set_color('black')  # Set the 'spine' to black

    bwith = 4 # Border width set to 2; setting the width of box as 2
    ax.spines['bottom'].set_linewidth(bwith)
    ax.spines['left'].set_linewidth(bwith)
    ax.spines['top'].set_linewidth(bwith)
    ax.spines['right'].set_linewidth(bwith)
    plt.savefig(f'/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_mass_S.png')
    plt.savefig(f'/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_mass_S.pdf')
    print("plot camparing S mass to /home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_mass_S.png")




def plot_camp_ratio_sl():
    import numpy as np,numpy
    import gvar as gv,gvar
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import style
    import pickle


    usd=pickle.load(open("/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/RI-MOM/m_udsl_boots.pickle","rb"))
    print(gvar.gvar(np.mean(usd['s']/usd['l']), np.std(usd['s']/usd['l'])) )
    ratio = gvar.gvar(np.mean(usd['s']/usd['l']), np.std(usd['s']/usd['l']))


    data_ratio_2p1p1 = [
        ["FLAG 2021",        27.23,0.10, 0.10,   0 ,   0],
        ["ETM 21A",         27.17, 0.32, 0.32, 0.56,0.38],
        ["MILC 17",         27.178,0.047,0.047,0.086,0.057],
        ["FNAL/MILC 14A",   27.35,  0.05,0.05,0.10,0.07],
        ["ETM 14",          26.66,  0.32,0.32,0.02,0.02]
    ]

    data_ratio_2p1=[
        ["FLAG 2021",        27.42 , 0.12, 0.12, 0 ,   0],
        # # ["$\chi$QCD 23",         27.80, 0.62,0.62,0,0 ],
        # ["$\chi$QCD 23",     27.39,0.36,0.36,0.13,0.13],
        ["CLQCD 23",           ratio.mean,ratio.sdev,ratio.sdev,0,0],
        ["ALPHA 19",        27.0,   1.0,  1.0,0.4,0.4],
        ["RBC/UKQCD 14B",   27.34,  0.21,0.21,   0,0 ],
        ["RBC/UKQCD 12",    27.36,  0.39,0.39,0.39,0.39],
        # ["PACS-CS 12",      26.8,    2.0,2.0,    0, 0],
        ["Laiho 11",        28.4,   0.5,  0.5, 1.3,1.3],
        ["BMW 10A, 10B",    27.53,  0.2,0.2,0.08,0.08],
        ["RBC/UKQCD 10A",   26.8,   0.8,0.8, 1.1,1.1],
        # ["Blum 10",         28.31,0.29,0.29,1.77,1.77],
        # ["PACS-CS 09",      31.2,  2.7, 2.7,   0,   0],
        ["MILC 09A",        27.41,0.05,0.05,0.23,0.23],
        ["MILC 09",         27.2, 0.1,0.1,0.3,0.3],
        # ["PACS-CS 08",      28.8,  0.4, 0.4,   0,   0],
        # ["RBC/UKQCD 08",    28.8,  0.4, 0.4, 1.6, 1.6]
    ]


    size = [0.13,0.1,0.82,0.8]       ##left,buttom, wide ,high
    plt.figure(figsize=(10, 10), dpi=140)  # Set figure size
    ax = plt.axes(size)

    def plot_point(list_data,y,color,fillstyle):
        err_up  = list_data[2]
        err_low = list_data[3]
        ax.errorbar(
            list_data[1], y, xerr=[[err_low],[err_up]],
            fmt='o',markersize=12,
            capsize=4,capthick=3,
            color=color,
            fillstyle=fillstyle
        )

        err_up  = (list_data[2]**2+list_data[4]**2)**(0.5)
        err_low = (list_data[3]**2+list_data[5]**2)**(0.5)
        ax.errorbar(
            list_data[1], y, xerr=[[err_low],[err_up]],
            fmt='o',
            elinewidth=3,markersize=12,
            capsize=6,capthick=3,
            color=color,fillstyle=fillstyle)

        ax.text(
            34,y-0.003,rf"{list_data[0]}",
            fontdict={'size':'15','color':'Black'}
        )

    y=1
    for i in range(len(data_ratio_2p1p1)):
        if data_ratio_2p1p1[i][0]=="FLAG 2021":
            plot_point(list_data=data_ratio_2p1p1[i],y=y,color="black",fillstyle="none")
        else:
            plot_point(list_data=data_ratio_2p1p1[i],y=y,color="green",fillstyle="none")
        y=y-0.01

    y_split0 = y+0.005
    ax.plot(
        np.linspace(20,40,100),[y_split0 for i in range(100)], color='black',
        linewidth=3,linestyle="-",
    )
    ax.fill_betweenx(
            np.linspace(y_split0,1,100),
            (data_ratio_2p1p1[0][1]+data_ratio_2p1p1[0][2])*np.ones(100),
            (data_ratio_2p1p1[0][1]-data_ratio_2p1p1[0][3])*np.ones(100),
            alpha=0.2,
            color="black",
    )


    for i in range(len(data_ratio_2p1)):
        if data_ratio_2p1[i][0]=="FLAG 2021":
            plot_point(list_data=data_ratio_2p1[i],y=y,color="black",fillstyle="none")
        elif data_ratio_2p1[i][0]=="CLQCD 23" or  data_ratio_2p1[i][0]=="$\chi$QCD 23":
            plot_point(list_data=data_ratio_2p1[i],y=y,color="red",fillstyle="full")
        else:
            plot_point(list_data=data_ratio_2p1[i],y=y,color="green",fillstyle="none")
        y=y-0.01
    y_split1 = y+0.005
    ax.fill_betweenx(
            np.linspace(y_split1-0.005,y_split0,100),
            (data_ratio_2p1[0][1]+data_ratio_2p1[0][2])*np.ones(100),
            (data_ratio_2p1[0][1]-data_ratio_2p1[0][3])*np.ones(100),
            alpha=0.2,
            color="black",
    )


    plt.text(
        24,0.96,r"$\bf{N_f=2+1+1}$",
        rotation=90,
        color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    )
    plt.text(
        24,0.88,r"$\bf{N_f=2+1}$",
        rotation=90,
        color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    )
    # plt.text(
    #                 0.98,0.1,r"$\bf{N_f=2}$",
    #                 rotation=90,
    #                 color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    #                 )

    plt.grid(False)
    # plt.xlabel(r'$F_\pi/F$',fontsize=30,labelpad = 3)	# x-axis title
    # plt.ylabel(r'',fontsize=30,labelpad = 3)	# x-axis title
    #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels

    ax.tick_params(axis='both',colors='black'), ## Set axis colors
    ax.tick_params( which='major',
        direction='in',
        width=3,length=10,) ## Set major ticks
    ax.minorticks_on()    ## Enable minor ticks
    ax.tick_params(axis="both",
        which="minor",
        direction="in",
        width=2, length=6)## Set minor ticks
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=0)
    # plt.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    plt.gca().set( xlim=(24.5, 37))
    plt.gca().set( ylim=(y_split1-0.005, 1.005))

    ## Title
    plt.title(r"$m_s/m_{ud}$", fontsize=40,
            color = 'black')
    #leg= ax.legend()
    # leg.get_frame().set_edgecolor('b')
    # leg.get_frame().set_linewidth(0.0)
    #plt.legend(loc='best')              #Define legend position; here it indicates upper right

    ax.spines['top'].set_color('black')  # Set the 'spine' to black
    ax.spines['bottom'].set_color('black')  # Set the 'spine' to black
    ax.spines['right'].set_color('black')  # Set the 'spine' to black
    ax.spines['left'].set_color('black')  # Set the 'spine' to black

    bwith = 4 # Border width set to 2; setting the width of box as 2
    ax.spines['bottom'].set_linewidth(bwith)
    ax.spines['left'].set_linewidth(bwith)
    ax.spines['top'].set_linewidth(bwith)
    ax.spines['right'].set_linewidth(bwith)
    plt.savefig(f'/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_ratio_sl.png')
    plt.savefig(f'/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_ratio_sl.pdf')
    print("plot camparing S mass to /home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_ratio_sl.png")






def plot_camp_ratio_ud():
    import numpy as np,numpy
    import gvar as gv,gvar
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import style
    import pickle


    usd=pickle.load(open("/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/RI-MOM/m_udsl_boots.pickle","rb"))
    print(gvar.gvar(np.mean(usd['u']/usd['d']), np.std(usd['u']/usd['d'])) )
    ratio = gvar.gvar(np.mean(usd['u']/usd['d']), np.std(usd['u']/usd['d']))


    data_ratio_2p1p1 = [
        ["FLAG 2021",            0.465, 0.024, 0.024,    0 ,     0],
        ["MILC 18",             0.4529,0.0048,0.0048,0.0150,0.0067],
        ["MILC 17",             0.4556,0.0055,0.0055,0.0115,0.0068],
        ["RM123 17",            0.513, 0.018,0.018,0.025,0.025],
        ["ETM 14",              0.470,0.056,0.056,0,0]
    ]

    data_ratio_2p1=[
        ["FLAG 2021",        0.485 , 0.019, 0.019, 0 ,   0],
        # ["CLQCD",           ratio.mean,ratio.sdev,ratio.sdev,0,0],
        ["CLQCD",               0.501,0.035,0.035,0.030,0.030],
        ["BWM",             0.485,0.011,0.011,0.016,0.016],
        ["MILC 16",          0.4582,0.0038,0.0038,0.0111,0.0137],
        # ["QCDSF/UKQCD 15",     0.52,    0.05,   0.05,     0,    0],
        # ["PACS-CS 12",         0.698,   0.051, 0.051,     0,    0],
        # ["Laiho 11",           0.401,   0.013, 0.013, 0.045,0.045],
        # ["BMW 10A, 10B",       0.448,   0.006, 0.006, 0.029,0.029],
        # ["Blum 10",            0.4818, 0.0096,0.0096,0.0860,0.0860],
        # ["MILC 09A",           0.432,   0.001, 0.001, 0.040,0.040],
        # ["MILC 09",             0.42,   0.0,   0.0,    0.04, 0.04],
        # ["MILC 04,HPQCD/MILC/UKQCD 04", 0.43,0.0,0.0,   0.08,0.08]
    ]


    size = [0.13,0.1,0.82,0.8]       ##left,buttom, wide ,high
    plt.figure(figsize=(10, 10), dpi=140)  # Set figure size
    ax = plt.axes(size)

    def plot_point(list_data,y,color,fillstyle):
        err_up  = list_data[2]
        err_low = list_data[3]
        ax.errorbar(
            list_data[1], y, xerr=[[err_low],[err_up]],
            fmt='o',markersize=12,
            capsize=4,capthick=3,
            color=color,
            fillstyle=fillstyle
        )

        err_up  = (list_data[2]**2+list_data[4]**2)**(0.5)
        err_low = (list_data[3]**2+list_data[5]**2)**(0.5)
        ax.errorbar(
            list_data[1], y, xerr=[[err_low],[err_up]],
            fmt='o',
            elinewidth=3,markersize=12,
            capsize=6,capthick=3,
            color=color,fillstyle=fillstyle)

        ax.text(
            0.78,y-0.003,list_data[0],
            fontdict={'size':'15','color':'Black'}
        )

    y=1
    for i in range(len(data_ratio_2p1p1)):
        if data_ratio_2p1p1[i][0]=="FLAG 2021":
            plot_point(list_data=data_ratio_2p1p1[i],y=y,color="black",fillstyle="none")
        else:
            plot_point(list_data=data_ratio_2p1p1[i],y=y,color="green",fillstyle="none")
        y=y-0.01

    y_split0 = y+0.005
    ax.plot(
        np.linspace(0,1.2,100),[y_split0 for i in range(100)], color='black',
        linewidth=3,linestyle="-",
    )

    ax.fill_betweenx(
            np.linspace(y_split0,1.1,100),
            (data_ratio_2p1p1[0][1]+data_ratio_2p1p1[0][2])*np.ones(100),
            (data_ratio_2p1p1[0][1]-data_ratio_2p1p1[0][3])*np.ones(100),
            alpha=0.2,
            color="black",
    )
    for i in range(len(data_ratio_2p1)):
        if data_ratio_2p1[i][0]=="FLAG 2021":
            plot_point(list_data=data_ratio_2p1[i],y=y,color="black",fillstyle="none")
        elif data_ratio_2p1[i][0]=="CLQCD":
            plot_point(list_data=data_ratio_2p1[i],y=y,color="red",fillstyle="full")
        else:
            plot_point(list_data=data_ratio_2p1[i],y=y,color="green",fillstyle="none")
        y=y-0.01
    y_split1 = y+0.005
    ax.fill_betweenx(
            np.linspace(y_split1-0.005,y_split0,100),
            (data_ratio_2p1[0][1]+data_ratio_2p1[0][2])*np.ones(100),
            (data_ratio_2p1[0][1]-data_ratio_2p1[0][3])*np.ones(100),
            alpha=0.2,
            color="black",
    )


    plt.text(
        0.29,0.96,r"$\bf{N_f=2+1+1}$",
        rotation=90,
        color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    )
    plt.text(
        0.29,0.92,r"$\bf{N_f=2+1}$",
        rotation=90,
        color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    )


    plt.grid(False)


    ax.tick_params(axis='both',colors='black'), ## Set axis colors
    ax.tick_params( which='major',
        direction='in',
        width=3,length=10,) ## Set major ticks
    ax.minorticks_on()    ## Enable minor ticks
    ax.tick_params(axis="both",
        which="minor",
        direction="in",
        width=2, length=6)## Set minor ticks
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=0)
    # plt.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    plt.gca().set( xlim=(0.33, 1.15))
    plt.gca().set( ylim=(y_split1-0.005, 1.005))

    ## Title
    plt.title(r"$m_u/m_{d}$", fontsize=40,
            color = 'black')
    #leg= ax.legend()
    # leg.get_frame().set_edgecolor('b')
    # leg.get_frame().set_linewidth(0.0)
    #plt.legend(loc='best')              #Define legend position; here it indicates upper right

    ax.spines['top'].set_color('black')  # Set the 'spine' to black
    ax.spines['bottom'].set_color('black')  # Set the 'spine' to black
    ax.spines['right'].set_color('black')  # Set the 'spine' to black
    ax.spines['left'].set_color('black')  # Set the 'spine' to black

    bwith = 4 # Border width set to 2; setting the width of box as 2
    ax.spines['bottom'].set_linewidth(bwith)
    ax.spines['left'].set_linewidth(bwith)
    ax.spines['top'].set_linewidth(bwith)
    ax.spines['right'].set_linewidth(bwith)
    plt.savefig(f'/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_ratio_ud.png')
    plt.savefig(f'/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_ratio_ud.pdf')
    print("plot ratio of u d mass to /home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_ratio_ud.png")

def plot_camp_u():
    import numpy as np,numpy
    import gvar as gv,gvar
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import style
    import pickle


    usd=pickle.load(open("/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/RI-MOM/m_udsl_boots.pickle","rb"))
    print(gvar.gvar(np.mean(usd['u']), np.std(usd['u'])) )
    s = 1000*gvar.gvar(np.mean(usd['u']), np.std(usd['u']))


    data_s_2p1=[
        ["FLAG 2021",        2.27,0.09,0.09, 0 ,   0],
        # ["$\chi$QCD 23",      2.422, 0.045, 0.045, 0 ,   0],
        ["CLQCD 23",           2.39,0.14,0.14,0.19,0.19],
        # ["CLQCD 23",           s.mean,s.sdev,s.sdev,0,0],
        ["BMW 16",          2.27,0.06,0.06,0.06,0.06]
    ]

    data_s_2p1p1 = [
        ["FLAG 2021",        2.14,0.08,0.08, 0 ,   0],
        ["FNAL/MILC/TUMQCD 18",  2.118,0.017, 0.017,0.034,0.034],
        ["RM123 17",         2.50, 0.15, 0.15,0.08,0.08],
    ]

    size = [0.13,0.1,0.82,0.8]       ##left,buttom, wide ,high
    plt.figure(figsize=(10, 10), dpi=140)  # Set figure size
    ax = plt.axes(size)

    def plot_point(list_data,y,color,fillstyle):
        err_up  = list_data[2]
        err_low = list_data[3]
        ax.errorbar(
            list_data[1], y, xerr=[[err_low],[err_up]],
            fmt='o',markersize=12,
            capsize=4,capthick=3,
            color=color,
            fillstyle=fillstyle
        )

        err_up  = (list_data[2]**2+list_data[4]**2)**(0.5)
        err_low = (list_data[3]**2+list_data[5]**2)**(0.5)
        ax.errorbar(
            list_data[1], y, xerr=[[err_low],[err_up]],
            fmt='o',
            elinewidth=3,markersize=12,
            capsize=6,capthick=3,
            color=color,fillstyle=fillstyle)

        ax.text(
                2.81,y-0.001,rf"{list_data[0]}",
            fontdict={'size':'15','color':'Black'}
        )

    y=1
    for i in range(len(data_s_2p1p1)):
        if data_s_2p1p1[i][0]=="FLAG 2021":
            plot_point(list_data=data_s_2p1p1[i],y=y,color="black",fillstyle="none")
            y=y-0.003
        else:
            plot_point(list_data=data_s_2p1p1[i],y=y,color="green",fillstyle="none")
        y=y-0.01
    y_split0 = y+0.005
    ax.fill_betweenx(
            np.linspace(1.1,y_split0,100),
            (data_s_2p1p1[0][1]+data_s_2p1p1[0][2])*np.ones(100),
            (data_s_2p1p1[0][1]-data_s_2p1p1[0][3])*np.ones(100),
            alpha=0.5,
            color="gray",
    )


    ax.plot(
        np.linspace(0,10,100),[y_split0 for i in range(100)], color='black',
        linewidth=3,linestyle="-",
    )

    for i in range(len(data_s_2p1)):
        if data_s_2p1[i][0]=="FLAG 2021":
            plot_point(list_data=data_s_2p1[i],y=y,color="black",fillstyle="none")
            y=y-0.003
        elif data_s_2p1[i][0]=="CLQCD 23" or data_s_2p1[i][0]=="$\chi$QCD 23":
            plot_point(list_data=data_s_2p1[i],y=y,color="red",fillstyle="full")
            if data_s_2p1[i][0]=="CLQCD 23":
                y=y-0.003
        else:
            plot_point(list_data=data_s_2p1[i],y=y,color="green",fillstyle="none")
        y=y-0.01
    y_split1 = y+0.005
    ax.fill_betweenx(
            np.linspace(y_split1-0.005,y_split0,100),
            (data_s_2p1[0][1]+data_s_2p1[0][2])*np.ones(100),
            (data_s_2p1[0][1]-data_s_2p1[0][3])*np.ones(100),
            alpha=0.5,
            color="gray",
    )


    plt.text(
        1.9,0.975,r"$\bf{N_f=2+1+1}$",
        rotation=90,
        color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    )
    plt.text(
        1.9,0.93,r"$\bf{N_f=2+1}$",
        rotation=90,
        color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    )
    # plt.text(
    #                 0.98,0.1,r"$\bf{N_f=2}$",
    #                 rotation=90,
    #                 color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    #                 )

    plt.grid(False)
    # plt.xlabel(r'$F_\pi/F$',fontsize=30,labelpad = 3)	# x-axis title
    # plt.ylabel(r'',fontsize=30,labelpad = 3)	# x-axis title
    #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels

    ax.tick_params(axis='both',colors='black'), ## Set axis colors
    ax.tick_params( which='major',
        direction='in',
        width=3,length=10,) ## Set major ticks
    ax.minorticks_on()    ## Enable minor ticks
    ax.tick_params(axis="both",
        which="minor",
        direction="in",
        width=2, length=6)## Set minor ticks
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=0)
    # plt.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    plt.gca().set( xlim=(2, 3.301))
    plt.gca().set( ylim=(y_split1-0.005, 1.005))

    ## Title
    plt.title(r"$m_u({\rm MeV})$", fontsize=40,
            color = 'black')
    #leg= ax.legend()
    # leg.get_frame().set_edgecolor('b')
    # leg.get_frame().set_linewidth(0.0)
    #plt.legend(loc='best')              #Define legend position; here it indicates upper right

    ax.spines['top'].set_color('black')  # Set the 'spine' to black
    ax.spines['bottom'].set_color('black')  # Set the 'spine' to black
    ax.spines['right'].set_color('black')  # Set the 'spine' to black
    ax.spines['left'].set_color('black')  # Set the 'spine' to black

    bwith = 4 # Border width set to 2; setting the width of box as 2
    ax.spines['bottom'].set_linewidth(bwith)
    ax.spines['left'].set_linewidth(bwith)
    ax.spines['top'].set_linewidth(bwith)
    ax.spines['right'].set_linewidth(bwith)
    plt.savefig(f'/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_mass_u.png')
    plt.savefig(f'/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_mass_u.pdf')
    print("plot camparing u mass to /home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_mass_u.png")


def plot_camp_d():
    import numpy as np,numpy
    import gvar as gv,gvar
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import style
    import pickle


    usd=pickle.load(open("/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/RI-MOM/m_udsl_boots.pickle","rb"))
    print(gvar.gvar(np.mean(usd['d']), np.std(usd['d'])) )
    s = 1000*gvar.gvar(np.mean(usd['d']), np.std(usd['d']))


    data_s_2p1=[
        ["FLAG 2021",        4.670,0.09,0.090, 0.0,   0.0],
        # ["$\chi$QCD 23",     5.041,0.046,0.046, 0 ,   0],
        ["CLQCD 23",         4.77,0.16,0.16,0.09,0.09 ],
        # ["CLQCD 23",           s.mean,s.sdev,s.sdev,0,0],
        ["BMW 16",           4.670,0.030,0.030, 0.064 ,   0.064],
    ]

    data_s_2p1p1 = [
        ["FLAG 2021",          4.70,0.05,0.05,0,0],
        ["FNAL/MILC/TUMQCD 18", 4.690,0.03,0.030, 0.045 ,   0.045],
        ["RM123 17",             4.88, 0.18, 0.18,0.08,0.08],
    ]

    size = [0.13,0.1,0.82,0.8]       ##left,buttom, wide ,high
    plt.figure(figsize=(10, 10), dpi=140)  # Set figure size
    ax = plt.axes(size)

    def plot_point(list_data,y,color,fillstyle):
        err_up  = list_data[2]
        err_low = list_data[3]
        ax.errorbar(
            list_data[1], y, xerr=[[err_low],[err_up]],
            fmt='o',markersize=12,
            capsize=4,capthick=3,
            color=color,
            fillstyle=fillstyle
        )

        err_up  = (list_data[2]**2+list_data[4]**2)**(0.5)
        err_low = (list_data[3]**2+list_data[5]**2)**(0.5)
        ax.errorbar(
            list_data[1], y, xerr=[[err_low],[err_up]],
            fmt='o',
            elinewidth=3,markersize=12,
            capsize=6,capthick=3,
            color=color,fillstyle=fillstyle)

        ax.text(
            5.3,y-0.001,rf"{list_data[0]}",
            fontdict={'size':'15','color':'Black'}
        )

    y=1
    for i in range(len(data_s_2p1p1)):
        if data_s_2p1p1[i][0]=="FLAG 2021":
            plot_point(list_data=data_s_2p1p1[i],y=y,color="black",fillstyle="none")
            y=y-0.003
        else:
            plot_point(list_data=data_s_2p1p1[i],y=y,color="green",fillstyle="none")
        y=y-0.01
    y_split0 = y+0.005
    ax.fill_betweenx(
            np.linspace(1.1,y_split0,100),
            (data_s_2p1p1[0][1]+data_s_2p1p1[0][2])*np.ones(100),
            (data_s_2p1p1[0][1]-data_s_2p1p1[0][3])*np.ones(100),
            alpha=0.5,
            color="gray",
    )


    ax.plot(
        np.linspace(0,10,100),[y_split0 for i in range(100)], color='black',
        linewidth=3,linestyle="-",
    )

    for i in range(len(data_s_2p1)):
        if data_s_2p1[i][0]=="FLAG 2021":
            plot_point(list_data=data_s_2p1[i],y=y,color="black",fillstyle="none")
            y=y-0.003
        elif data_s_2p1[i][0]=="CLQCD 23" or data_s_2p1[i][0]=="$\chi$QCD 23":
            plot_point(list_data=data_s_2p1[i],y=y,color="red",fillstyle="full")
            if data_s_2p1[i][0]=="CLQCD 23":
                y=y-0.003
        else:
            plot_point(list_data=data_s_2p1[i],y=y,color="green",fillstyle="none")
        y=y-0.01
    y_split1 = y+0.005
    ax.fill_betweenx(
            np.linspace(y_split1-0.005,y_split0,100),
            (data_s_2p1[0][1]+data_s_2p1[0][2])*np.ones(100),
            (data_s_2p1[0][1]-data_s_2p1[0][3])*np.ones(100),
            alpha=0.5,
            color="gray",
    )


    plt.text(
        4.3,0.975,r"$\bf{N_f=2+1+1}$",
        rotation=90,
        color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    )
    plt.text(
        4.3,0.93,r"$\bf{N_f=2+1}$",
        rotation=90,
        color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    )
    # plt.text(
    #                 0.98,0.1,r"$\bf{N_f=2}$",
    #                 rotation=90,
    #                 color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    #                 )

    plt.grid(False)
    # plt.xlabel(r'$F_\pi/F$',fontsize=30,labelpad = 3)	# x-axis title
    # plt.ylabel(r'',fontsize=30,labelpad = 3)	# x-axis title
    #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels

    ax.tick_params(axis='both',colors='black'), ## Set axis colors
    ax.tick_params( which='major',
        direction='in',
        width=3,length=10,) ## Set major ticks
    ax.minorticks_on()    ## Enable minor ticks
    ax.tick_params(axis="both",
        which="minor",
        direction="in",
        width=2, length=6)## Set minor ticks
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=0)
    # plt.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    plt.gca().set( xlim=(4.4,5.81))
    plt.gca().set( ylim=(y_split1-0.005, 1.005))

    ## Title
    plt.title(r"$m_d({\rm MeV})$", fontsize=40,
            color = 'black')
    #leg= ax.legend()
    # leg.get_frame().set_edgecolor('b')
    # leg.get_frame().set_linewidth(0.0)
    #plt.legend(loc='best')              #Define legend position; here it indicates upper right

    ax.spines['top'].set_color('black')  # Set the 'spine' to black
    ax.spines['bottom'].set_color('black')  # Set the 'spine' to black
    ax.spines['right'].set_color('black')  # Set the 'spine' to black
    ax.spines['left'].set_color('black')  # Set the 'spine' to black

    bwith = 4 # Border width set to 2; setting the width of box as 2
    ax.spines['bottom'].set_linewidth(bwith)
    ax.spines['left'].set_linewidth(bwith)
    ax.spines['top'].set_linewidth(bwith)
    ax.spines['right'].set_linewidth(bwith)
    plt.savefig(f'/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_mass_d.png')
    plt.savefig(f'/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_mass_d.pdf')
    print("plot camparing u mass to /home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_mass_d.png")


def plot_camp_sigma(sigma_plot):
    import numpy as np,numpy
    import gvar as gv,gvar
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import style
    import pickle


    # usd=pickle.load(open("/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/RI-MOM/m_udsl_boots.pickle","rb"))
    # print(gvar.gvar(np.mean(usd['d']), np.std(usd['d'])) )
    # s = 1000*gvar.gvar(np.mean(usd['d']), np.std(usd['d']))
    data_s_2p1p1 = [
        [    "FLAG 2021",        286,    23, 23,  0, 0 ], #1
        [    "ETM 21A ",         267.7, 1.8,1.8,1.1,1.1], #2
        [    "ETM 17E",          318,  21,21,21,21     ], #3
        [    "ETM 13",          280, 8,8,15,15        ]     #4
    ]

    data_s_2p1=[
        ["FLAG 2021",           272,5,5, 0.0,   0.0],
        # ["$\chi$QCD 23",        267.3,2.3,2.3, 0,0],
        ["CLQCD 23",            268.4,3.0,3.0,0.2,0.2],
        # ["CLQCD 23",            sigma_plot.mean,sigma_plot.sdev,sigma_plot.sdev,  0,0],
        ["$\chi$QCD 21",        260.3,0.7,0.7,1.7,1.7  ],
        ["JLQCD 17A",           274,13,13,29,29 ],
        ["JLQCD 16B",           270.0,1.3,1.3,4.8,4.8],
        ["RBC/UKQCD 15E",       274.2,2.8,2.8,4.0,4.0],
        ["RBC/UKQCD 14B",       275.9,1.9,1.9,1.0,1.0],
        ["BMW 13",              271,4,4,1,1],
        ["Borsanyi 12",         272.3,1.2,1.2,1.4,1.4],
        ["MILC 10A",            281.5,3.4,3.4,11.0,4.47],
        ["MILC 09A, SU(3)-fit",   279,1,1,4.47,4.47],
        ["MILC 09A, SU(2)-fit",   280,2,2,5.65,5.65],
        ["MILC 09",             278,1,1,5.83,5.385],
    ]

    data_s_2=[
        ["FLAG 2021",           266,10,10, 0.0,   0.0],
        ["Engel 14",            263,3,3,4,4],
        ["Brandt 13",           261,13,13,1,1],
        ['ETM 13',              283,7,7,17,17],
        ['ETM 12',              299,26,26,29,29],
        ['ETM 09C',             270,5,5,4,3],
        ['ETM 08',              264,3,3,5,5],
    ]




    size = [0.13,0.1,0.82,0.8]       ##left,buttom, wide ,high
    plt.figure(figsize=(10, 10), dpi=140)  # Set figure size
    ax = plt.axes(size)

    def plot_point(list_data,y,color,fillstyle):
        err_up  = list_data[2]
        err_low = list_data[3]
        ax.errorbar(
            list_data[1], y, xerr=[[err_low],[err_up]],
            fmt='o',markersize=12,
            capsize=4,capthick=3,
            color=color,
            fillstyle=fillstyle
        )

        err_up  = (list_data[2]**2+list_data[4]**2)**(0.5)
        err_low = (list_data[3]**2+list_data[5]**2)**(0.5)
        ax.errorbar(
            list_data[1], y, xerr=[[err_low],[err_up]],
            fmt='o',
            elinewidth=3,markersize=12,
            capsize=6,capthick=3,
            color=color,fillstyle=fillstyle)

        ax.text(
            355,y-0.003,rf"{list_data[0]}",
            fontdict={'size':'15','color':'Black'}
        )

    y=1
    for i in range(len(data_s_2p1p1)):
        if data_s_2p1p1[i][0]=="FLAG 2021":
            plot_point(list_data=data_s_2p1p1[i],y=y,color="black",fillstyle="none")
            y=y-0.003
        else:
            plot_point(list_data=data_s_2p1p1[i],y=y,color="green",fillstyle="none")
        y=y-0.01
    y_split0 = y+0.005
    ax.fill_betweenx(
            np.linspace(1.1,y_split0,100),
            (data_s_2p1p1[0][1]+data_s_2p1p1[0][2])*np.ones(100),
            (data_s_2p1p1[0][1]-data_s_2p1p1[0][3])*np.ones(100),
            alpha=0.5,
            color="gray",
    )


    ax.plot(
        np.linspace(200,500,100),[y_split0 for i in range(100)], color='black',
        linewidth=3,linestyle="-",
    )

    for i in range(len(data_s_2p1)):
        if data_s_2p1[i][0]=="FLAG 2021":
            plot_point(list_data=data_s_2p1[i],y=y,color="black",fillstyle="none")
            y=y-0.003
        elif data_s_2p1[i][0]=="CLQCD 23" or data_s_2p1[i][0]=="$\chi$QCD 23":
            plot_point(list_data=data_s_2p1[i],y=y,color="red",fillstyle="full")
            if data_s_2p1[i][0]=="CLQCD 23":
                y=y-0.003
        else:
            plot_point(list_data=data_s_2p1[i],y=y,color="green",fillstyle="none")
        y=y-0.01
    y_split1 = y+0.005
    ax.fill_betweenx(
            np.linspace(y_split1,y_split0,100),
            (data_s_2p1[0][1]+data_s_2p1[0][2])*np.ones(100),
            (data_s_2p1[0][1]-data_s_2p1[0][3])*np.ones(100),
            alpha=0.5,
            color="gray",
    )
    ax.plot(
        np.linspace(200,500,100),[y_split1 for i in range(100)], color='black',
        linewidth=3,linestyle="-",
    )

    for i in range(len(data_s_2)):
        if data_s_2[i][0]=="FLAG 2021":
            plot_point(list_data=data_s_2[i],y=y,color="black",fillstyle="none")
            y=y-0.003
        elif data_s_2[i][0]=="CLQCD 23" or data_s_2[i][0]=="$\chi$QCD 23":
            plot_point(list_data=data_s_2[i],y=y,color="red",fillstyle="full")
            if data_s_2p1[i][0]=="CLQCD 23":
                y=y-0.003
        else:
            plot_point(list_data=data_s_2[i],y=y,color="green",fillstyle="none")
        y=y-0.01
    y_split2 = y+0.005
    ax.fill_betweenx(
            np.linspace(y_split2-0.005,y_split1,100),
            (data_s_2[0][1]+data_s_2[0][2])*np.ones(100),
            (data_s_2[0][1]-data_s_2[0][3])*np.ones(100),
            alpha=0.5,
            color="gray",
    )



    plt.text(
        220,0.96,r"$\bf{N_f=2+1+1}$",
        rotation=90,
        color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    )
    plt.text(
        220,0.88,r"$\bf{N_f=2+1}$",
        rotation=90,
        color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    )
    plt.text(
        220,0.77,r"$\bf{N_f=2}$",
        rotation=90,
        color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    )

    plt.grid(False)
    # plt.xlabel(r'$F_\pi/F$',fontsize=30,labelpad = 3)	# x-axis title
    # plt.ylabel(r'',fontsize=30,labelpad = 3)	# x-axis title
    #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels

    ax.tick_params(axis='both',colors='black'), ## Set axis colors
    ax.tick_params( which='major',
        direction='in',
        width=3,length=10,) ## Set major ticks
    ax.minorticks_on()    ## Enable minor ticks
    ax.tick_params(axis="both",
        which="minor",
        direction="in",
        width=2, length=6)## Set minor ticks
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=0)
    # plt.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    plt.gca().set( xlim=(230,420))
    plt.gca().set( ylim=(y_split2-0.005, 1.005))

    ## Title
    plt.title(r"$\Sigma^{1/3}({\rm MeV})$", fontsize=40,
            color = 'black')
    #leg= ax.legend()
    # leg.get_frame().set_edgecolor('b')
    # leg.get_frame().set_linewidth(0.0)
    #plt.legend(loc='best')              #Define legend position; here it indicates upper right

    ax.spines['top'].set_color('black')  # Set the 'spine' to black
    ax.spines['bottom'].set_color('black')  # Set the 'spine' to black
    ax.spines['right'].set_color('black')  # Set the 'spine' to black
    ax.spines['left'].set_color('black')  # Set the 'spine' to black

    bwith = 4 # Border width set to 2; setting the width of box as 2
    ax.spines['bottom'].set_linewidth(bwith)
    ax.spines['left'].set_linewidth(bwith)
    ax.spines['top'].set_linewidth(bwith)
    ax.spines['right'].set_linewidth(bwith)
    plt.savefig(f'/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_lecs_sigma.png')
    plt.savefig(f'/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_lecs_sigma.pdf')
    print("plot camparing u mass to /home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_lecs_sigma.png")


def plot_camp_F(f_plot):
    import numpy as np,numpy
    import gvar as gv,gvar
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import style
    import pickle


    # usd=pickle.load(open("/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/RI-MOM/m_udsl_boots.pickle","rb"))
    # print(gvar.gvar(np.mean(usd['d']), np.std(usd['d'])) )
    # s = 1000*gvar.gvar(np.mean(usd['d']), np.std(usd['d']))
    data_s_2p1p1 = [
        [    "FLAG 2021",        85.63,    0.27, 0.27,  0, 0 ], #1
        [    "ETM 21A ",         86.85, 0.23,0.23,0.26,0.26], #2
        [    "ETM 21",           85.60,  0.04,0.04,0.13,0.13     ], #3
    ]

    data_s_2p1=[
        ["FLAG 2021",           86.83,0.59,0.59, 0.0,   0.0],
        # ["$\chi$QCD 23",        86.26,0.18,0.18,0,0],
        ["CLQCD 23",            86.1,0.7,0.7,1.4,1.4],
        # ["CLQCD 23",            f_plot.mean,f_plot.sdev,f_plot.sdev,  0,0],
        ['RBC/UKQCD 15E',        86.80,0.11,0.11,0.15,0.15],
        ['RBC/UKQCD 14B',       86.63,0.12,0.12,0.13,0.13],
        ['BMW 13',              88.0,1.3,1.3,0.3,0.3],
        ['Borsanyi 12',         86.78,0.05,0.05,0.25,0.25],
        ['NPLQCD 11',           86.8,2.1,2.1,3.4,3.3],
        ['MILC 10',             87.0,0.4,0.4,0.5,0.5],
        ['MILC 10A',            87.5,1.0,1.0,2.6,0.7],
        ['MILC 09A, SU(3)-fit', 86.8,0.2,0.2,0.4,0.4],
        ['MILC 09A, SU(2)-fit', 87.4,0.6,0.6,1.0,0.9],
        ['MILC 09',             87.66,0.17,0.17,0.52,0.28]
    ]

    data_s_2=[
        ["FLAG 2021",           85.9,1.2,1.2, 0.0,   0.0],
        # ['ETM 20A',             86.46,0.06,0.06,2.4,2.4],
        # ['ETM 15A',             86.3,2.8,2.8,0,0],
        ['Engel 14',            85.8,0.7,0.7,2.0,2.0],
        ['Brandt 13',           84,0.8,0.8,0.2,0.2],
        ['QCDSF 13',            86,1,1,0,0],
        ['ETM 09C',             85.91,0.07,0.07,0.07,0.078],
        ['ETM 08',              86.6,0.7,0.7,0.7,0.7]
    ]




    size = [0.13,0.1,0.82,0.8]       ##left,buttom, wide ,high
    plt.figure(figsize=(10, 10), dpi=140)  # Set figure size
    ax = plt.axes(size)

    def plot_point(list_data,y,color,fillstyle):
        err_up  = list_data[2]
        err_low = list_data[3]
        ax.errorbar(
            list_data[1], y, xerr=[[err_low],[err_up]],
            fmt='o',markersize=12,
            capsize=4,capthick=3,
            color=color,
            fillstyle=fillstyle
        )

        err_up  = (list_data[2]**2+list_data[4]**2)**(0.5)
        err_low = (list_data[3]**2+list_data[5]**2)**(0.5)
        ax.errorbar(
            list_data[1], y, xerr=[[err_low],[err_up]],
            fmt='o',
            elinewidth=3,markersize=12,
            capsize=6,capthick=3,
            color=color,fillstyle=fillstyle)

        ax.text(
            92,y-0.003,rf"{list_data[0]}",
            fontdict={'size':'15','color':'Black'}
        )

    y=1
    for i in range(len(data_s_2p1p1)):
        if data_s_2p1p1[i][0]=="FLAG 2021":
            plot_point(list_data=data_s_2p1p1[i],y=y,color="black",fillstyle="none")
            y=y-0.003
        else:
            plot_point(list_data=data_s_2p1p1[i],y=y,color="green",fillstyle="none")
        y=y-0.01
    y_split0 = y+0.005
    ax.fill_betweenx(
            np.linspace(1.1,y_split0,100),
            (data_s_2p1p1[0][1]+data_s_2p1p1[0][2])*np.ones(100),
            (data_s_2p1p1[0][1]-data_s_2p1p1[0][3])*np.ones(100),
            alpha=0.5,
            color="gray",
    )


    ax.plot(
        np.linspace(80,120,100),[y_split0 for i in range(100)], color='black',
        linewidth=3,linestyle="-",
    )

    for i in range(len(data_s_2p1)):
        if data_s_2p1[i][0]=="FLAG 2021":
            plot_point(list_data=data_s_2p1[i],y=y,color="black",fillstyle="none")
            y=y-0.003
        elif data_s_2p1[i][0]=="CLQCD 23" or data_s_2p1[i][0]=="$\chi$QCD 23":
            plot_point(list_data=data_s_2p1[i],y=y,color="red",fillstyle="full")
            if data_s_2p1[i][0]=="CLQCD 23":
                y=y-0.003
        else:
            plot_point(list_data=data_s_2p1[i],y=y,color="green",fillstyle="none")
        y=y-0.01
    y_split1 = y+0.005
    ax.fill_betweenx(
            np.linspace(y_split1,y_split0,100),
            (data_s_2p1[0][1]+data_s_2p1[0][2])*np.ones(100),
            (data_s_2p1[0][1]-data_s_2p1[0][3])*np.ones(100),
            alpha=0.5,
            color="gray",
    )
    ax.plot(
        np.linspace(80,120,100),[y_split1 for i in range(100)], color='black',
        linewidth=3,linestyle="-",
    )

    for i in range(len(data_s_2)):
        if data_s_2[i][0]=="FLAG 2021":
            plot_point(list_data=data_s_2[i],y=y,color="black",fillstyle="none")
            y=y-0.003
        elif data_s_2[i][0]=="CLQCD 23" or data_s_2[i][0]=="$\chi$QCD 23":
            plot_point(list_data=data_s_2[i],y=y,color="red",fillstyle="full")
            if data_s_2p1[i][0]=="CLQCD 23":
                y=y-0.003
        else:
            plot_point(list_data=data_s_2[i],y=y,color="green",fillstyle="none")
        y=y-0.01
    y_split2 = y+0.005
    ax.fill_betweenx(
            np.linspace(y_split2-0.005,y_split1,100),
            (data_s_2[0][1]+data_s_2[0][2])*np.ones(100),
            (data_s_2[0][1]-data_s_2[0][3])*np.ones(100),
            alpha=0.5,
            color="gray",
    )



    plt.text(
        81,0.96,r"$\bf{N_f=2+1+1}$",
        rotation=90,
        color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    )
    plt.text(
        81,0.88,r"$\bf{N_f=2+1}$",
        rotation=90,
        color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    )
    plt.text(
        81,0.80,r"$\bf{N_f=2}$",
        rotation=90,
        color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    )

    plt.grid(False)
    # plt.xlabel(r'$F_\pi/F$',fontsize=30,labelpad = 3)	# x-axis title
    # plt.ylabel(r'',fontsize=30,labelpad = 3)	# x-axis title
    #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels

    ax.tick_params(axis='both',colors='black'), ## Set axis colors
    ax.tick_params( which='major',
        direction='in',
        width=3,length=10,) ## Set major ticks
    ax.minorticks_on()    ## Enable minor ticks
    ax.tick_params(axis="both",
        which="minor",
        direction="in",
        width=2, length=6)## Set minor ticks
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=0)
    # plt.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    plt.gca().set( xlim=(82,97.5))
    plt.gca().set( ylim=(y_split2-0.005, 1.005))

    ## Title
    plt.title(r"$F({\rm MeV})$", fontsize=40,
            color = 'black')
    #leg= ax.legend()
    # leg.get_frame().set_edgecolor('b')
    # leg.get_frame().set_linewidth(0.0)
    #plt.legend(loc='best')              #Define legend position; here it indicates upper right

    ax.spines['top'].set_color('black')  # Set the 'spine' to black
    ax.spines['bottom'].set_color('black')  # Set the 'spine' to black
    ax.spines['right'].set_color('black')  # Set the 'spine' to black
    ax.spines['left'].set_color('black')  # Set the 'spine' to black

    bwith = 4 # Border width set to 2; setting the width of box as 2
    ax.spines['bottom'].set_linewidth(bwith)
    ax.spines['left'].set_linewidth(bwith)
    ax.spines['top'].set_linewidth(bwith)
    ax.spines['right'].set_linewidth(bwith)
    plt.savefig(f'/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_lecs_F.png')
    plt.savefig(f'/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_lecs_F.pdf')
    print("plot camparing F to /home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_lecs_F.png")


def plot_camp_Fka(f_plot):
    import numpy as np,numpy
    import gvar as gv,gvar
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib import style
    import pickle


    # usd=pickle.load(open("/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/RI-MOM/m_udsl_boots.pickle","rb"))
    # print(gvar.gvar(np.mean(usd['d']), np.std(usd['d'])) )
    # s = 1000*gvar.gvar(np.mean(usd['d']), np.std(usd['d']))
    data_s_2p1p1 = [
        [    "FLAG 2021",        155.7,    0.3, 0.3,  0, 0 ], #1
        [    "ETM 14E",          154.4, 1.5,1.5,1.3,1.3],
        [    "FNAL/MILC 14A",    155.92,0.13,0.13,0.35,0.23], #2
        [    "HPQCD 13A",        155.37,0.20,0.20,0.27,0.27       ], #3
        [   "MILC 13A",          155.80,0.34,0.34,0.54,0.54],
        [   "ETM 10E",           159.6,2.0,2.0,0,0]
    ]

    data_s_2p1=[
        ["FLAG 2021",           155.7,0.3,0.3, 0.0,   0.0],
        # ["$\chi$QCD 23",        155.7,0.5,0.5,0,0],
        ["CLQCD 23",            153.8,0.7,0.7,2.7,2.7],
        # ["CLQCD 23",            f_plot.mean,f_plot.sdev,f_plot.sdev,  0,0],
        ["RBC/UKQCD 14B",       155.15,0.89,0.89,0,0],
        ['RBC/UKQCD 12',        152.1,3.0,3.0,1.7,1.7],
        ['MILC 10',             156.1,0.4,0.4,0.6,0.9],
        ['RBC/UKQCD 10A',       148.8,2.0,2.0,3.0,3.0],
        ['MILC 09A',            153.8,0.3,0.3,3.9,3.9],
        ['MILC 09A',            156.2,0.3,0.3,1.1,1.1],
        ['MILC 09',             154.3,0.4,0.4,2.1,3.4],
        ['MILC 09',             156.5,0.4,0.4,1,2.7],
        ['Aubin 08',            153.9,1.7,1.7,4.4,4.4],
        ['HPQCD/UKQCD 07',      156.7,0.7,0.7,1.9,1.9],
        ['MILC 04',             156.6,1.0,1.0,3.6,3.6]
    ]

    data_s_2=[
        ["FLAG 2021",           157.5,2.4,2.4, 0.0,   0.0],
        ['ETM 14D',             153.4,7.5,7.5,0.0,0.0],
        ['ETM 09',              157.5,0.8,0.8,2.28,2.28]
    ]




    size = [0.13,0.1,0.82,0.8]       ##left,buttom, wide ,high
    plt.figure(figsize=(10, 10), dpi=140)  # Set figure size
    ax = plt.axes(size)

    def plot_point(list_data,y,color,fillstyle):
        err_up  = list_data[2]
        err_low = list_data[3]
        ax.errorbar(
            list_data[1], y, xerr=[[err_low],[err_up]],
            fmt='o',markersize=12,
            capsize=4,capthick=3,
            color=color,
            fillstyle=fillstyle
        )

        err_up  = (list_data[2]**2+list_data[4]**2)**(0.5)
        err_low = (list_data[3]**2+list_data[5]**2)**(0.5)
        ax.errorbar(
            list_data[1], y, xerr=[[err_low],[err_up]],
            fmt='o',
            elinewidth=3,markersize=12,
            capsize=6,capthick=3,
            color=color,fillstyle=fillstyle)

        ax.text(
            165,y-0.003,rf"{list_data[0]}",
            fontdict={'size':'15','color':'Black'}
        )

    y=1
    for i in range(len(data_s_2p1p1)):
        if data_s_2p1p1[i][0]=="FLAG 2021":
            plot_point(list_data=data_s_2p1p1[i],y=y,color="black",fillstyle="none")
            y=y-0.003
        else:
            plot_point(list_data=data_s_2p1p1[i],y=y,color="green",fillstyle="none")
        y=y-0.01
    y_split0 = y+0.005
    ax.fill_betweenx(
        np.linspace(1.1,y_split0,100),
        (data_s_2p1p1[0][1]+data_s_2p1p1[0][2])*np.ones(100),
        (data_s_2p1p1[0][1]-data_s_2p1p1[0][3])*np.ones(100),
        alpha=0.5,
        color="gray",
    )


    ax.plot(
        np.linspace(80,1200,100),[y_split0 for i in range(100)], color='black',
        linewidth=3,linestyle="-",
    )

    for i in range(len(data_s_2p1)):
        if data_s_2p1[i][0]=="FLAG 2021":
            plot_point(list_data=data_s_2p1[i],y=y,color="black",fillstyle="none")
            y=y-0.003
        elif data_s_2p1[i][0]=="CLQCD 23" or data_s_2p1[i][0]=="$\chi$QCD 23":
            plot_point(list_data=data_s_2p1[i],y=y,color="red",fillstyle="full")
            if data_s_2p1[i][0]=="CLQCD 23":
                y=y-0.003
        else:
            plot_point(list_data=data_s_2p1[i],y=y,color="green",fillstyle="none")
        y=y-0.01
    y_split1 = y+0.005
    ax.fill_betweenx(
            np.linspace(y_split1,y_split0,100),
            (data_s_2p1[0][1]+data_s_2p1[0][2])*np.ones(100),
            (data_s_2p1[0][1]-data_s_2p1[0][3])*np.ones(100),
            alpha=0.5,
            color="gray",
    )
    ax.plot(
        np.linspace(80,1200,100),[y_split1 for i in range(100)], color='black',
        linewidth=3,linestyle="-",
    )

    for i in range(len(data_s_2)):
        if data_s_2[i][0]=="FLAG 2021":
            plot_point(list_data=data_s_2[i],y=y,color="black",fillstyle="none")
            y=y-0.003
        elif data_s_2[i][0]=="CLQCD 23" or data_s_2[i][0]=="$\chi$QCD 23":
            plot_point(list_data=data_s_2[i],y=y,color="red",fillstyle="full")
            if data_s_2p1[i][0]=="CLQCD 23":
                y=y-0.003
        else:
            plot_point(list_data=data_s_2[i],y=y,color="green",fillstyle="none")
        y=y-0.01
    y_split2 = y+0.005
    ax.fill_betweenx(
            np.linspace(y_split2-0.005,y_split1,100),
            (data_s_2[0][1]+data_s_2[0][2])*np.ones(100),
            (data_s_2[0][1]-data_s_2[0][3])*np.ones(100),
            alpha=0.5,
            color="gray",
    )



    plt.text(
        143,0.94,r"$\bf{N_f=2+1+1}$",
        rotation=90,
        color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    )
    plt.text(
        143,0.84,r"$\bf{N_f=2+1}$",
        rotation=90,
        color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    )
    plt.text(
        143,0.77,r"$\bf{N_f=2}$",
        rotation=90,
        color='black', fontdict={'size':'20','color':'black','weight':'heavy'}
    )

    plt.grid(False)
    # plt.xlabel(r'$F_\pi/F$',fontsize=30,labelpad = 3)	# x-axis title
    # plt.ylabel(r'',fontsize=30,labelpad = 3)	# x-axis title
    #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels

    ax.tick_params(axis='both',colors='black'), ## Set axis colors
    ax.tick_params( which='major',
        direction='in',
        width=3,length=10,) ## Set major ticks
    ax.minorticks_on()    ## Enable minor ticks
    ax.tick_params(axis="both",
        which="minor",
        direction="in",
        width=2, length=6)## Set minor ticks
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=0)
    # plt.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    plt.gca().set( xlim=(145,175))
    plt.gca().set( ylim=(y_split2-0.005, 1.005))

    ## Title
    plt.title(r"$f_{K^\pm}({\rm MeV})$", fontsize=40,
            color = 'black')
    #leg= ax.legend()
    # leg.get_frame().set_edgecolor('b')
    # leg.get_frame().set_linewidth(0.0)
    #plt.legend(loc='best')              #Define legend position; here it indicates upper right

    ax.spines['top'].set_color('black')  # Set the 'spine' to black
    ax.spines['bottom'].set_color('black')  # Set the 'spine' to black
    ax.spines['right'].set_color('black')  # Set the 'spine' to black
    ax.spines['left'].set_color('black')  # Set the 'spine' to black

    bwith = 4 # Border width set to 2; setting the width of box as 2
    ax.spines['bottom'].set_linewidth(bwith)
    ax.spines['left'].set_linewidth(bwith)
    ax.spines['top'].set_linewidth(bwith)
    ax.spines['right'].set_linewidth(bwith)
    plt.savefig(f'/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_lecs_Fka.png')
    plt.savefig(f'/home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_lecs_Fka.pdf')
    print("plot camparing F to /home/huzhch/LQCD_analysis/quark_mass_joint_fit/global_kaon/output/figure/campring_lecs_Fka.png")





if __name__ == '__main__':
    # lowences = pickle.load(open('/home/huzhch/LQCD_analysis/quark_mass_joint_fit/fit_chipt/lowencs.pickle','rb'))
    # # print(dir)
    # statistics = len(lowences['F'])
    # F_new = gvar.gvar(numpy.mean(lowences['F']),numpy.std(lowences['F']))
    # sigma_plot = gvar.gvar(numpy.mean(lowences['sigma']),numpy.std(lowences['sigma']))**(1/3)

    # plot_camp_s()
    # plot_camp_ratio_sl()
    plot_camp_ratio_ud()
    # plot_camp_u()
    # plot_camp_d()
    # plot_camp_sigma(sigma_plot*1e+3)
    # plot_camp_sigma(0)
    # plot_camp_F(0)
    # plot_camp_Fka(gvar.gvar("153.8(0.7)"))
    # plot_camp_Fka(0)
    # plot_camp_l()
