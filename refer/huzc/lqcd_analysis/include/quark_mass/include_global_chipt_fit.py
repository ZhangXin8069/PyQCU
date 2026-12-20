import numpy as np
import gvar as gv
from mpi4py import MPI
import matplotlib
import matplotlib.pyplot as plt
plt.switch_backend('Agg')
from matplotlib import style
import numpy as np,numpy
import gvar as gv,gvar
import sys
import pickle
import include.include_object
import include.include_general as general
    #####################joint fit for chipt######################------------------------------------------

def statistics(arr_1D):
    return gvar.gvar(numpy.mean(arr_1D),numpy.std(arr_1D))
def func_statistics(arr_1D):
    return gvar.gvar(numpy.mean(arr_1D),numpy.std(arr_1D))

def joint_chipt_vulome(inp, p):     ##fitting function to be fitted
    func = {'m_pi2':[],  'F_pi':[]}
    lam = 4 * np.pi * p['F']
    nf=2
    for i in np.array(range(inp['length'])):

        yv = p['sigma']/(p['F']**2)/(lam**2)*inp['m_vq'][i]
        ys = p['sigma']/(p['F']**2)/(lam**2)*inp['m_sq'][i]

        func['m_pi2'].append(
                2* lam**2 *yv*(1 + p['cm']*inp['lattice'][i]**2 + p['cml']*np.exp(-inp['pi'][i]*inp['L'][i]/0.197))\
                                *(1+2/nf*( (2*yv-ys)*np.log(2*yv)+ (yv-ys) ) + 2*yv*(2*p['a8']-p['a5']) + 2*ys*nf*(2*p['a6']-p['a4']))
                                )
        func['F_pi'].append(
                ( p['F'] * (1+p['cf']*inp['lattice'][i]**2+p['cfl']*np.exp(-inp['pi'][i]*inp['L'][i]/0.197)) \
                                *( 1 - nf/2*(yv+ys)*np.log(yv+ys) + p['a5']*yv + p['a4']*nf*ys  )
                    )        )
    return func

def joint_chipt_novulome(inp, p):     ##fitting function to be fitted
    func = {'m_pi2':[],  'F_pi':[]}
    lam = 4 * np.pi * p['F']
    nf=2
    for i in np.array(range(inp['length'])):
        # print(i)
        yv = p['sigma']/(p['F']**2)/(lam**2)*inp['m_vq'][i]
        ys = p['sigma']/(p['F']**2)/(lam**2)*inp['m_sq'][i]

        func['m_pi2'].append(
                2* lam**2 *yv*(1 + p['cm']*inp['lattice'][i]**2 )\
                                *(1+2/nf*( (2*yv-ys)*np.log(2*yv)+ (yv-ys) ) + 2*yv*(2*p['a8']-p['a5']) + 2*ys*nf*(2*p['a6']-p['a4']))
                                )
        func['F_pi'].append(
                ( p['F'] * (1+p['cf']*inp['lattice'][i]**2) \
                                *( 1 - nf/2*(yv+ys)*np.log(yv+ys) + p['a5']*yv + p['a4']*nf*ys  )
                    )        )
    return func


def plot_chi_relation(output_path,para_keys,data_chifit,zc,lattice,length,sea_loc,cfg_name_arr):  #-------------------------------------------------------------------------------------------------------------------------------
    def quark2func(p,quark_mass):
        nf=2
        lam = 4 * np.pi * p['F']
        y = p['sigma']/(p['F']**2)/(lam**2)*quark_mass       # dimension 100
        m_pi2 = 2* lam**2 *y \
                    *(1+2/nf*( y*np.log(2*y) ) + 2*y*(2*p['a8']-p['a5']) + 2*y*nf*(2*p['a6']-p['a4']))
        func = m_pi2/quark_mass
        return func



    def corre_v2s(p, v_quark_mass,s_quark_mass,pion_mass,lattice):
        nf=2
        lam = 4 * np.pi * p['F']
        lat2Gev = 0.1973/lattice

        yv = p['sigma']/(p['F']**2)/(lam**2)*(v_quark_mass*lat2Gev)       # dimension 100
        ys = p['sigma']/(p['F']**2)/(lam**2)*(s_quark_mass*lat2Gev)       # dimension 100

        cloop_v_eq_s = 1+2/nf*( yv*np.log(2*yv) ) + 2*yv*(2*p['a8']-p['a5']) + 2*yv*nf*(2*p['a6']-p['a4'])
        cloop_v_nq_s = 1+2/nf*( (2*yv-ys)*np.log(2*yv)+ (yv-ys) ) + 2*yv*(2*p['a8']-p['a5']) + 2*ys*nf*(2*p['a6']-p['a4'])

        func = (pion_mass*lat2Gev)**2/(v_quark_mass*lat2Gev)*cloop_v_eq_s/cloop_v_nq_s
        return func

    def corre_v2s_disp(p, v_quark_mass,s_quark_mass,pion_mass,lattice,lentgh,m_eta_sea):
        nf=2
        lam = 4 * np.pi * p['F']
        lat2Gev = 0.1973/lattice

        m_eta_phys = 0.68989
        yv = p['sigma']/(p['F']**2)/(lam**2)*(v_quark_mass*lat2Gev)       # dimension 100
        ys = p['sigma']/(p['F']**2)/(lam**2)*(s_quark_mass*lat2Gev)       # dimension 100

        cloop_v_eq_s = 1+2/nf*( ys*np.log(2*ys) ) + 2*ys*(2*p['a8']-p['a5']) + 2*ys*nf*(2*p['a6']-p['a4'])
        cloop_v_nq_s = 1+2/nf*( (2*yv-ys)*np.log(2*yv)+ (yv-ys) ) + 2*yv*(2*p['a8']-p['a5']) + 2*ys*nf*(2*p['a6']-p['a4'])
        cdisp = (1 + p['cm']*lattice**2 + p['cml']*np.exp(-pion_mass*lentgh/0.1973)-p['cms']*(m_eta_phys**2-(m_eta_sea*lat2Gev)**2))
        # cdisp = 1

        func = (pion_mass*lat2Gev)**2/(v_quark_mass*lat2Gev)*cloop_v_eq_s/cloop_v_nq_s/cdisp

        return func

    # save_lowencs_path = f"{output_path}/lowencs_fit-{fit_type}.pickle"
    lowencs = pickle.load( open(save_lowencs_path,'rb'))

    nB = len(lowencs['F'])
    err_fac =(nB/(nB-1))**(1/2)



    quark_mass_arr = np.linspace(0.0001,0.030,1000)
    data_func_chipt = np.zeros((nB,quark_mass_arr.shape[0]))
    for i in range(nB):
        lowenc={}
        for k in para_keys:
            lowenc[k] = lowencs[k][i]
        data_func_chipt[i,:] = quark2func(lowenc,quark_mass_arr)
    func_chipt = gv.gvar(np.mean(data_func_chipt,axis=0),err_fac*np.std(data_func_chipt,axis=0))


    obser_v2s = np.array([[gv.gvar(0,0)]*3]*11)
    lowenc = {}
    temp = np.zeros(nB)
    for ens in range(11):
        for i in range(3):
            for n in range(nB):
                for k in para_keys:
                    lowenc[k] = lowencs[k][n]
                temp[n] = corre_v2s(
                    lowenc,
                    data_chifit[ens][i].m_quark[n]*zc[3*ens+i,n],
                    data_chifit[ens][sea_loc[ens]].m_quark[n]*zc[3*ens+i,n],
                    data_chifit[ens][i].m_pi[n],
                    lattice[3*ens+i,n]
                )
            obser_v2s[ens,i] = gv.gvar(np.mean(temp),err_fac*np.std(temp))
    # print(obser_v2s)

    obser_v2s_disp = np.array([[gv.gvar(0,0)]*3]*11)
    lowenc = {}
    temp = np.zeros(nB)
    for ens in range(11):
        for i in range(3):
            for n in range(nB):
                for k in para_keys:
                    lowenc[k] = lowencs[k][n]
                temp[n] = corre_v2s_disp(
                    lowenc,
                    data_chifit[ens][i].m_quark[n]*zc[3*ens+i,n],
                    data_chifit[ens][sea_loc[ens]].m_quark[n]*zc[3*ens+i][n],
                    data_chifit[ens][i].m_pi[n],
                    lattice[3*ens+i,n],
                    length[3*ens+i]
                )
            obser_v2s_disp[ens,i] = gv.gvar(np.mean(temp),err_fac*np.std(temp))
    # print(obser_v2s_disp)



    m_vq     = np.array([[gv.gvar(0,0)]*3]*11)
    err_m_vq = np.array([[0.0]*3]*11)
    # m_sq     = np.array([[gv.gvar(0,0)]*3]*11)
    # err_m_sq = np.array([[0.0]*3]*11)

    for i in range(11):                         #i ensemble
        for j in range(3):                      #j valance
            m_vq[i][j] = gv.gvar(
                np.mean( data_chifit[i][j].m_quark*zc[3*i+j,:]*0.1973/lattice[3*i+j,:]),
                np.std(data_chifit[i][j].m_quark*zc[3*i+j,:]*0.1973/lattice[3*i+j,:])
            )


    ax=[0]*11
    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    # size = [0.13,0.1,0.82,0.8]       ##left,buttom, wide ,high
    for ens in range(11):
        # ens=1
        # ax[ens] = plt.subplot(1,1,1)
        ax[ens] = plt.subplot(3,4,ens+1)
        # ax[ens] = plt.axes(size)
        ax[ens].fill_between(
                    quark_mass_arr,
                    [(a.mean-a.sdev) for a in func_chipt],
                    [(a.mean+a.sdev) for a in func_chipt],
                    alpha=0.3,
                    color="green",
                    label=f"Continuum"
        )

        ax[ens].plot(
                quark_mass_arr,
                [(a.mean) for a in func_chipt],
                color="green",
                linewidth=3,linestyle="-",
        )
        color = "red"
        ax[ens].errorbar([a.mean for a in m_vq[ens][:]] ,[a.mean for a in obser_v2s_disp[ens][:]],
                yerr=[a.sdev for a in obser_v2s_disp[ens][:]],
                ecolor=color,
                linewidth=0 ,elinewidth=3,
                marker='o', markersize=8,color=color,
                label = f"corrected",
                capthick=5,                                                             # Error cap width
                capsize=5,                                                              # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
        )
        color = "blue"
        ax[ens].errorbar([a.mean for a in m_vq[ens][:]] ,[a.mean for a in obser_v2s[ens][:]],
                yerr=[a.sdev for a in obser_v2s[ens][:]],
                ecolor=color,
                linewidth=0 ,elinewidth=3,
                marker='s', markersize=8,color=color,
                label = f"uncorrected",
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
                    )
        plt.gca().set( ylim=(4.6, 5.6))
        plt.gca().set( xlim=(0, 0.0299))
        leg = ax[ens].legend(loc=(1.3,0.5),
                            frameon=False,
                            fontsize=20)

        plt.grid(False)
        if ens==4:
            plt.ylabel(r'$m_{\pi}^2/m_q/{\rm{GeV}}$',fontsize=25,labelpad = 3)	# x-axis title

        if ens==9:
            plt.text(0.9,-0.3,r'$m_{q}/GeV$',transform=ax[ens].transAxes,fontsize=25)
        # plt.xlabel(r'$m_{q}/GeV$',fontsize=8,labelpad = 3)	# x-axis title

        ax[ens].tick_params(axis='both',colors='black'), ## Set axis colors
        ax[ens].tick_params( which='major',
            direction='in',
            width=3,length=10,) ## Set major ticks
        ax[ens].minorticks_on()    ## Enable minor ticks
        ax[ens].tick_params(axis="both",
            which="minor",
            direction="in",
            width=2, length=6)## Set minor ticks
        # plt.xticks(fontsize=30)
        # plt.yticks(fontsize=30)
        # plt.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
        # plt.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
        # plt.gca().set( xlim=(0, 25))
        # plt.gca().set( ylim=(0, 0.13))

        ## Title
        plt.title(f"{cfg_name_arr[ens]}", fontsize=15,
                color = 'black')
        #leg= ax.legend()
        # leg.get_frame().set_edgecolor('b')
        # leg.get_frame().set_linewidth(0.0)
        #plt.legend(loc='best')              #Define legend position; here it indicates upper right

        ax[ens].spines['top'].set_color('black')  # Set the 'spine' to black
        ax[ens].spines['bottom'].set_color('black')  # Set the 'spine' to black
        ax[ens].spines['right'].set_color('black')  # Set the 'spine' to black
        ax[ens].spines['left'].set_color('black')  # Set the 'spine' to black

        bwith = 4 # Border width set to 2; setting the width of box as 2
        ax[ens].spines['bottom'].set_linewidth(bwith)
        ax[ens].spines['left'].set_linewidth(bwith)
        ax[ens].spines['top'].set_linewidth(bwith)
        ax[ens].spines['right'].set_linewidth(bwith)
        # plt.savefig(f"{output_path}/corre_effects/corre_chipt_{cfg_name_arr[i]}.png")
            # print(f"plot correlation mpi2/m_q in --> \"{output_path}/corre_effects/corre_chipt_{cfg_name_arr[i]}.png\"")
        plt.subplots_adjust(left=0.1,right=0.98,top=0.95, bottom=0.1, wspace=0.3, hspace=0.3)    # wspace horizontal spacing between subplots; hspace is the vertical distance between subplots; left is the position within the figure
    plt.savefig(f"{output_path}/corre_effects/corre_chipt_new.png")
    print(f"plot correlation mpi2/m_q in --> \"{output_path}/corre_effects/corre_chipt_new.png\"")

    # ---------------------------------------------------
    # ax=[0]*11
    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    size = [0.13,0.15,0.82,0.8]       ##left,buttom, wide ,high
    ax = plt.axes(size)
    # ax = plt.subplot()
    ax.fill_between(
            quark_mass_arr,
            [(a.mean-a.sdev) for a in func_chipt],
            [(a.mean+a.sdev) for a in func_chipt],
            alpha=0.6,
            color="lightgrey",
            label=f"Continuum"
    )
    ax.plot(
        quark_mass_arr,
        [(a.mean) for a in func_chipt],
        color="black",
        linewidth=3,linestyle="-",
            )
    for ens in range(11):
        if (ens<6):
            color = "red"
            mark  = "x"
        elif(ens<10):
            color = "blue"
            mark  = "^"
        else:
            color = "darkgreen"
            mark  = "o"

        label = "False"
        if ens==0:
            label=r"$a=0.1053$fm"
            ax.errorbar([a.mean for a in m_vq[ens][:]] ,[a.mean for a in obser_v2s_disp[ens][:]],
                yerr=[a.sdev for a in obser_v2s_disp[ens][:]],
                ecolor=color,
                linewidth=0 ,elinewidth=3,
                marker=mark, markersize=20,color=color,
                label = label,
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
                                )
        elif ens==6:
            label=r"$a=0.0775$fm"
            ax.errorbar([a.mean for a in m_vq[ens][:]] ,[a.mean for a in obser_v2s_disp[ens][:]],
                yerr=[a.sdev for a in obser_v2s_disp[ens][:]],
                ecolor=color,
                linewidth=0 ,elinewidth=3,
                marker=mark, markersize=15,color=color,
                label = label,
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
            )
        elif ens==10:
            label=r"$a=0.0519$fm"
            ax.errorbar([a.mean for a in m_vq[ens][:]] ,[a.mean for a in obser_v2s_disp[ens][:]],
                yerr=[a.sdev for a in obser_v2s_disp[ens][:]],
                ecolor=color,
                linewidth=0 ,elinewidth=3,
                marker=mark, markersize=15,color=color,
                label = label,
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
            )
        else:
            ax.errorbar([a.mean for a in m_vq[ens][:]] ,[a.mean for a in obser_v2s_disp[ens][:]],
                    yerr=[a.sdev for a in obser_v2s_disp[ens][:]],
                    ecolor=color,
                    linewidth=0 ,elinewidth=3,
                    marker=mark, markersize=15,color=color,
                    capthick=5,                         # Error cap width
                    capsize=5,                          # Error cap size
                    mew=1,
                    linestyle="none",
                    fillstyle='none'
            )

    plt.gca().set( xlim=(0, 0.0299))
    plt.gca().set( ylim=(4.60, 5.6))
    leg = ax.legend(loc='upper right',
                    frameon=False,
                    fontsize=25,ncol=2)

    plt.grid(False)
    plt.xlabel(r'$m_{q}(GeV)$',fontsize=35,labelpad = 3)	# x-axis title
    plt.ylabel(r'$m_{\pi}^2/m_q$(GeV)',fontsize=35,labelpad = 3)	# x-axis title

    ax.tick_params(axis='both',colors='black'), ## Set axis colors
    ax.tick_params( which='major',
        direction='in',
        width=5,length=12) ## Set major ticks
    ax.minorticks_on()    ## Enable minor ticks
    ax.tick_params(axis="both",
        which="minor",
        direction="in",
        width=3, length=8)## Set minor ticks
    plt.xticks(fontsize=30)
    plt.yticks(fontsize=30)
    # plt.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.gca().set( xlim=(0, 25))
    # plt.gca().set( ylim=(0, 0.13))

    ax.spines['top'].set_color('black')  # Set the 'spine' to black
    ax.spines['bottom'].set_color('black')  # Set the 'spine' to black
    ax.spines['right'].set_color('black')  # Set the 'spine' to black
    ax.spines['left'].set_color('black')  # Set the 'spine' to black

    bwith = 4 # Border width set to 2; setting the width of box as 2
    ax.spines['bottom'].set_linewidth(bwith)
    ax.spines['left'].set_linewidth(bwith)
    ax.spines['top'].set_linewidth(bwith)
    ax.spines['right'].set_linewidth(bwith)
    plt.savefig(f"{output_path}/corre_effects/corre_chipt_unit.png")
    plt.savefig(f"{output_path}/corre_effects/corre_chipt_unit.pdf")
    print(f"plot correlation mpi2/m_q in --> \"{output_path}/corre_effects/corre_chipt_unit.png\"")

    return 0






#-------------------------------------------------------------------------------------------------------------------------------
def plot_chi_relation_updata(output_path,
            para_keys,data_chifit,zc,lattice,length,
            sea_loc,cfg_name_arr,sea_loc_s,
            fit_type):  #-------------------------------------------------------------------------------------------------------------------------------
    print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    def quark2func(p,quark_mass,a,alpha):
        nf=2
        lam = 4 * np.pi * p['F']
        y = p['sigma']/(p['F']**2)/(lam**2)*quark_mass       # dimension 100
        if fit_type=="a2":
            m_pi2 = 2* lam**2 *y \
                    *(1+2/nf*( y*np.log(2*y) ) + 2*y*(2*p['a8']-p['a5']) + 2*y*nf*(2*p['a6']-p['a4']))\
                    *(1+p['c_a']*a**2)
        elif fit_type=="axalpha":
            m_pi2 = 2* lam**2 *y \
                    *(1+2/nf*( y*np.log(2*y) ) + 2*y*(2*p['a8']-p['a5']) + 2*y*nf*(2*p['a6']-p['a4']))\
                    *(1+p['c_alpha']*a*alpha)
        elif fit_type=="a2_plus_axalpha":
            m_pi2 = 2* lam**2 *y \
                    *(1+2/nf*( y*np.log(2*y) ) + 2*y*(2*p['a8']-p['a5']) + 2*y*nf*(2*p['a6']-p['a4']))\
                    *(1 + p['c_a']*a**2 + p['c_alpha']*a*alpha)
        else:
            print(general.get_func_name(), f"there is no {fit_type} case, please check fit_type.")
            raise ValueError
        func = m_pi2/quark_mass
        return func



    def corre_v2s(p, v_quark_mass,s_quark_mass,pion_mass,lattice):
        nf=2
        lam = 4 * np.pi * p['F']
        lat2Gev = 0.1973/lattice

        yv = p['sigma']/(p['F']**2)/(lam**2)*(v_quark_mass*lat2Gev)       # dimension 100
        ys = p['sigma']/(p['F']**2)/(lam**2)*(s_quark_mass*lat2Gev)       # dimension 100

        cloop_v_eq_s = 1+2/nf*( yv*np.log(2*yv) ) + 2*yv*(2*p['a8']-p['a5']) + 2*yv*nf*(2*p['a6']-p['a4'])
        cloop_v_nq_s = 1+2/nf*( (2*yv-ys)*np.log(2*yv)+ (yv-ys) ) + 2*yv*(2*p['a8']-p['a5']) + 2*ys*nf*(2*p['a6']-p['a4'])

        func = (pion_mass*lat2Gev)**2/(v_quark_mass*lat2Gev)*cloop_v_eq_s/cloop_v_nq_s
        return func

    def corre_v2s_disp(p, v_quark_mass,s_quark_mass,pion_mass,lattice,lentgh,m_eta_sea,alpha):
        nf=2
        lam = 4 * np.pi * p['F']
        lat2Gev = 0.1973/lattice
        m_eta_phys = 0.68989

        yv = p['sigma']/(p['F']**2)/(lam**2)*(v_quark_mass*lat2Gev)       # dimension 100
        ys = p['sigma']/(p['F']**2)/(lam**2)*(s_quark_mass*lat2Gev)       # dimension 100

        cloop_v_eq_s = 1+2/nf*( yv*np.log(2*yv) ) + 2*yv*(2*p['a8']-p['a5']) + 2*yv*nf*(2*p['a6']-p['a4'])
        cloop_v_nq_s = 1+2/nf*( (2*yv-ys)*np.log(2*yv)+ (yv-ys) ) + 2*yv*(2*p['a8']-p['a5']) + 2*ys*nf*(2*p['a6']-p['a4'])

        if fit_type=="a2":
            cor_a=(1 + p['c_a']*lattice**2)
        elif fit_type=="axalpha":
            cor_a=(1 + p['c_alpha']*lattice*alpha)
        elif fit_type=="a2_plus_axalpha":
            cor_a=(1 + p['c_a']*lattice**2+ p['c_alpha']*lattice*alpha)
        else:
            print(general.get_func_name(), f"there is no {fit_type} case, please check fit_type.")
            raise ValueError

        cdisp =cor_a *( 1 + p['c_l']*np.exp(-pion_mass*lentgh/0.1973) + p['c_s']*(-m_eta_phys**2+(m_eta_sea*lat2Gev)**2) )
        func = (pion_mass*lat2Gev)**2/(v_quark_mass*lat2Gev)*cloop_v_eq_s/cloop_v_nq_s/cdisp
        return func

    import include.include_information_clover as info_clover
    clover_info = info_clover.Information_clover()
    # paras = pickle.load(open(save_lowencs_path,'rb'))
    save_lowencs_path = f"{output_path}/lowencs_fit-{fit_type}.pickle"
    lowencs = pickle.load( open(save_lowencs_path,'rb'))
    print(general.get_func_name(),f"load data [{save_lowencs_path}]")
    nB = len(lowencs['F'])
    err_fac =(nB/(nB-1))**(1/2)



    quark_mass_arr = np.linspace(0.0001,0.040,1000)
    data_func_chipt = np.zeros((nB,quark_mass_arr.shape[0]))
    for i in range(nB):
        lowenc={}
        for k in para_keys:
            lowenc[k] = lowencs[k][i]
        data_func_chipt[i,:] = quark2func(lowenc,quark_mass_arr,a=0,alpha=0)
    func_chipt0 = gv.gvar(np.mean(data_func_chipt,axis=0),err_fac*np.std(data_func_chipt,axis=0))

    for i in range(nB):
        lowenc={}
        for k in para_keys:
            lowenc[k] = lowencs[k][i]
        data_func_chipt[i,:] = quark2func(lowenc,quark_mass_arr,a=0.10530,alpha=0.2397)
    func_chipt1 = gv.gvar(np.mean(data_func_chipt,axis=0),err_fac*np.std(data_func_chipt,axis=0))

    for i in range(nB):
        lowenc={}
        for k in para_keys:
            lowenc[k] = lowencs[k][i]
        data_func_chipt[i,:] = quark2func(lowenc,quark_mass_arr,a=0.07746,alpha=0.2234)
    func_chipt07 = gv.gvar(np.mean(data_func_chipt,axis=0),err_fac*np.std(data_func_chipt,axis=0))

    for i in range(nB):
        lowenc={}
        for k in para_keys:
            lowenc[k] = lowencs[k][i]
        data_func_chipt[i,:] = quark2func(lowenc,quark_mass_arr,a=0.05187,alpha=0.2035)
    func_chipt05 = gv.gvar(np.mean(data_func_chipt,axis=0),err_fac*np.std(data_func_chipt,axis=0))

    # for i in range(nB):
    #     lowenc={}
    #     for k in para_keys:
    #         lowenc[k] = lowencs[k][i]
    #     data_func_chipt[i,:] = quark2func(lowenc,quark_mass_arr)
    # func_chipt1 = gv.gvar(np.mean(data_func_chipt,axis=0),err_fac*np.std(data_func_chipt,axis=0))








    obser_v2s = np.array([[gv.gvar(0,0)]*3]*11)
    lowenc = {}
    temp = np.zeros(nB)
    for ens in range(11):
        for i in range(3):
            for n in range(nB):
                for k in para_keys:
                    lowenc[k] = lowencs[k][n]
                temp[n] = corre_v2s(
                    lowenc,
                    data_chifit[ens][i].m_quark[n]*zc[3*ens+i,n],
                    data_chifit[ens][sea_loc[ens]].m_quark[n]*zc[3*ens+i,n],
                    data_chifit[ens][i].m_pi[n],
                    lattice[3*ens+i,n]
                )
            obser_v2s[ens,i] = gv.gvar(np.mean(temp),err_fac*np.std(temp))
    # print(obser_v2s)

    obser_v2s_disp = np.array([[gv.gvar(0,0)]*3]*11)
    lowenc = {}
    temp = np.zeros(nB)
    para_keys = list(lowencs.keys())
    for ens in range(11):
        alpha = clover_info.setup['alpha'][ens]
        for i in range(3):
            for n in range(nB):
                for k in para_keys:
                    lowenc[k] = lowencs[k][n]
                temp[n] = corre_v2s_disp(
                    lowenc,
                    data_chifit[ens][i].m_quark[n]*zc[3*ens+i,n],
                    data_chifit[ens][sea_loc[ens]].m_quark[n]*zc[3*ens+i][n],
                    data_chifit[ens][i].m_pi[n],
                    lattice[3*ens+i,n],
                    length[3*ens+i],
                    m_eta_sea=data_chifit[ens][3+sea_loc_s[ens]].m_pi[n],
                    alpha=alpha
                )
            obser_v2s_disp[ens,i] = gv.gvar(np.mean(temp),err_fac*np.std(temp))
    # print(obser_v2s_disp)



    m_vq     = np.array([[gv.gvar(0,0)]*3]*11)
    err_m_vq = np.array([[0.0]*3]*11)
    # m_sq     = np.array([[gv.gvar(0,0)]*3]*11)
    # err_m_sq = np.array([[0.0]*3]*11)

    for i in range(11):                         #i ensemble
        for j in range(3):                      #j valance
            m_vq[i][j] = gv.gvar(
                np.mean( data_chifit[i][j].m_quark*zc[3*i+j,:]*0.1973/lattice[3*i+j,:]),
                np.std(data_chifit[i][j].m_quark*zc[3*i+j,:]*0.1973/lattice[3*i+j,:])
            )


    ax=[0]*11
    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    # size = [0.13,0.1,0.82,0.8]       ##left,buttom, wide ,high
    for ens in range(11):
        # ens=1
        # ax[ens] = plt.subplot(1,1,1)
        ax[ens] = plt.subplot(3,4,ens+1)
        # ax[ens] = plt.axes(size)
        ax[ens].fill_between(
                    quark_mass_arr,
                    [(a.mean-a.sdev) for a in func_chipt0],
                    [(a.mean+a.sdev) for a in func_chipt0],
                    alpha=0.3,
                    color="green",
                    label=f"Continuum"
        )

        ax[ens].plot(
                quark_mass_arr,
                [(a.mean) for a in func_chipt0],
                color="green",
                linewidth=3,linestyle="-",
        )
        color = "red"
        ax[ens].errorbar([a.mean for a in m_vq[ens][:]] ,[a.mean for a in obser_v2s_disp[ens][:]],
                yerr=[a.sdev for a in obser_v2s_disp[ens][:]],
                ecolor=color,
                linewidth=0 ,elinewidth=3,
                marker='o', markersize=8,color=color,
                label = f"corrected",
                capthick=5,                                                             # Error cap width
                capsize=5,                                                              # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
                                )
        color = "blue"
        ax[ens].errorbar([a.mean for a in m_vq[ens][:]] ,[a.mean for a in obser_v2s[ens][:]],
                yerr=[a.sdev for a in obser_v2s[ens][:]],
                ecolor=color,
                linewidth=0 ,elinewidth=3,
                marker='s', markersize=8,color=color,
                label = f"uncorrected",
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
                    )
        plt.gca().set( ylim=(4.6, 5.8))
        plt.gca().set( xlim=(0, 0.04))
        leg = ax[ens].legend(
            loc=(1.3,0.5),
            frameon=False,
            fontsize=20
        )

        plt.grid(False)
        if ens==4:
            plt.ylabel(r'$m_{\pi}^2/m_q/{\rm{GeV}}$',fontsize=25,labelpad = 3)	# x-axis title

        if ens==9:
            plt.text(0.9,-0.3,r'$m_{q}/GeV$',transform=ax[ens].transAxes,fontsize=25)
        # plt.xlabel(r'$m_{q}/GeV$',fontsize=8,labelpad = 3)	# x-axis title

        ax[ens].tick_params(axis='both',colors='black'), ## Set axis colors
        ax[ens].tick_params( which='major',
            direction='in',
            width=3,length=10,) ## Set major ticks
        ax[ens].minorticks_on()    ## Enable minor ticks
        ax[ens].tick_params(axis="both",
            which="minor",
            direction="in",
            width=2, length=6)## Set minor ticks
        # plt.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
        # plt.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
        # plt.gca().set( xlim=(0, 25))
        # plt.gca().set( ylim=(0, 0.13))

        ## Title
        plt.title(f"{cfg_name_arr[ens]}", fontsize=15,
                color = 'black')
        #leg= ax.legend()
        # leg.get_frame().set_edgecolor('b')
        # leg.get_frame().set_linewidth(0.0)
        #plt.legend(loc='best')              #Define legend position; here it indicates upper right

        ax[ens].spines['top'].set_color('black')  # Set the 'spine' to black
        ax[ens].spines['bottom'].set_color('black')  # Set the 'spine' to black
        ax[ens].spines['right'].set_color('black')  # Set the 'spine' to black
        ax[ens].spines['left'].set_color('black')  # Set the 'spine' to black

        bwith = 4 # Border width set to 2; setting the width of box as 2
        ax[ens].spines['bottom'].set_linewidth(bwith)
        ax[ens].spines['left'].set_linewidth(bwith)
        ax[ens].spines['top'].set_linewidth(bwith)
        ax[ens].spines['right'].set_linewidth(bwith)
        # plt.savefig(f"{output_path}/corre_effects/corre_chipt_{cfg_name_arr[i]}.png")
            # print(f"plot correlation mpi2/m_q in --> \"{output_path}/corre_effects/corre_chipt_{cfg_name_arr[i]}.png\"")
        plt.subplots_adjust(left=0.1,right=0.98,top=0.95, bottom=0.1, wspace=0.3, hspace=0.3)    # wspace horizontal spacing between subplots; hspace is the vertical distance between subplots; left is the position within the figure
    # plt.savefig(f"{output_path}/corre_effects/corre_chipt_new.png")
    # print(f"plot correlation mpi2/m_q in --> \"{output_path}/corre_effects/corre_chipt_new.png\"")

    # ---------------------------------------------------
    # ax=[0]*11
    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    size = [0.13,0.15,0.82,0.8]       ##left,buttom, wide ,high
    ax = plt.axes(size)
    # ax = plt.subplot()


    ax.fill_between(
                    quark_mass_arr,
                    [(a.mean-a.sdev) for a in func_chipt1],
                    [(a.mean+a.sdev) for a in func_chipt1],
                    alpha=0.05,
                    color="red",
    )
    ax.plot(
        quark_mass_arr,
        [(a.mean) for a in func_chipt1],
        color="red",
        linewidth=3,
        linestyle=":",
        # label=r"$a=0.1053{\rm fm}$"
    )

    ax.fill_between(
                    quark_mass_arr,
                    [(a.mean-a.sdev) for a in func_chipt07],
                    [(a.mean+a.sdev) for a in func_chipt07],
                    alpha=0.1,
                    color="blue",
                    # label=f"Continuum"
    )


    ax.plot(
        quark_mass_arr,
        [(a.mean) for a in func_chipt07],
        color="blue",
        linewidth=3,linestyle="-.",
        # label=r"$a=0.0775{\rm fm}$"
    )

    ax.fill_between(
                    quark_mass_arr,
                    [(a.mean-a.sdev) for a in func_chipt05],
                    [(a.mean+a.sdev) for a in func_chipt05],
                    alpha=0.15,
                    color="green",
                    # label=f"Continuum"
    )
    ax.plot(
        quark_mass_arr,
        [(a.mean) for a in func_chipt05],
        color="green",
        linewidth=3,linestyle="--",
        # label=r"$a=0.0519{\rm fm}$"
    )

    ax.fill_between(
                    quark_mass_arr,
                    [(a.mean-a.sdev) for a in func_chipt0],
                    [(a.mean+a.sdev) for a in func_chipt0],
                    alpha=0.2,
                    # color="lightgrey",
                    color="black",
    )
    ax.plot(
        quark_mass_arr,
        [(a.mean) for a in func_chipt0],
        color="black",
        linewidth=3,
        linestyle="-",
        label=f"Continuum"
    )




    # ax.fill_between(
    #         quark_mass_arr,
    #         [(a.mean-a.sdev) for a in func_chipt],
    #         [(a.mean+a.sdev) for a in func_chipt],
    #         alpha=0.6,
    #         color="lightgrey",
    #         label=f"Continuum"
    # )
    # ax.plot(
    #     quark_mass_arr,
    #     [(a.mean) for a in func_chipt],
    #     color="black",
    #     linewidth=3,linestyle="-",
    #         )
    for ens in range(11):
        if (ens<6):
            color = "red"
            mark  = "x"
        elif(ens<10):
            color = "blue"
            mark  = "^"
        else:
            color = "darkgreen"
            mark  = "o"

        label = "False"
        if ens==0:
            label=r"$a=0.1053$fm"
            ax.errorbar([a.mean for a in m_vq[ens][:]] ,[a.mean for a in obser_v2s_disp[ens][:]],
                yerr=[a.sdev for a in obser_v2s_disp[ens][:]],
                ecolor=color,
                linewidth=0 ,elinewidth=3,
                marker=mark, markersize=20,color=color,
                label = label,
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
                                )
        elif ens==6:
            label=r"$a=0.0775$fm"
            ax.errorbar([a.mean for a in m_vq[ens][:]] ,[a.mean for a in obser_v2s_disp[ens][:]],
                yerr=[a.sdev for a in obser_v2s_disp[ens][:]],
                ecolor=color,
                linewidth=0 ,elinewidth=3,
                marker=mark, markersize=15,color=color,
                label = label,
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
            )
        elif ens==10:
            label=r"$a=0.0519$fm"
            ax.errorbar([a.mean for a in m_vq[ens][:]] ,[a.mean for a in obser_v2s_disp[ens][:]],
                yerr=[a.sdev for a in obser_v2s_disp[ens][:]],
                ecolor=color,
                linewidth=0 ,elinewidth=3,
                marker=mark, markersize=15,color=color,
                label = label,
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                # fillstyle='none'
            )
        else:
            ax.errorbar([a.mean for a in m_vq[ens][:]] ,[a.mean for a in obser_v2s_disp[ens][:]],
                    yerr=[a.sdev for a in obser_v2s_disp[ens][:]],
                    ecolor=color,
                    linewidth=0 ,elinewidth=3,
                    marker=mark, markersize=15,color=color,
                    capthick=5,                         # Error cap width
                    capsize=5,                          # Error cap size
                    mew=1,
                    linestyle="none",
                    fillstyle='none'
            )

    plt.gca().set( xlim=(0, 0.04))
    plt.gca().set( ylim=(4.6, 5.8))
    leg = ax.legend(loc='upper right',
                    frameon=False,
                    fontsize=25,ncol=1)

    plt.grid(False)
    plt.xlabel(r'$m_{q}(GeV)$',fontsize=35,labelpad = 3)	# x-axis title
    plt.ylabel(r'$m_{\pi}^2/m_q$(GeV)',fontsize=35,labelpad = 3)	# x-axis title

    ax.tick_params(axis='both',colors='black'), ## Set axis colors
    ax.tick_params( which='major',
        direction='in',
        width=5,length=15) ## Set major ticks
    ax.minorticks_on()    ## Enable minor ticks
    ax.tick_params(axis="both",
        which="minor",
        direction="in",
        width=3, length=8)## Set minor ticks
    plt.xticks(numpy.linspace(start=0.0,stop=0.04,num=5),fontsize=30)
    plt.yticks(numpy.linspace(start=4.8,stop=5.8,num=6),fontsize=30)
    # plt.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.gca().set( xlim=(0, 25))

    ax.spines['top'].set_color('black')  # Set the 'spine' to black
    ax.spines['bottom'].set_color('black')  # Set the 'spine' to black
    ax.spines['right'].set_color('black')  # Set the 'spine' to black
    ax.spines['left'].set_color('black')  # Set the 'spine' to black

    bwith = 4 # Border width set to 2; setting the width of box as 2
    ax.spines['bottom'].set_linewidth(bwith)
    ax.spines['left'].set_linewidth(bwith)
    ax.spines['top'].set_linewidth(bwith)
    ax.spines['right'].set_linewidth(bwith)
    plt.savefig(f"{output_path}/corre_effects/corre_chipt_unit_updata_fit-{fit_type}.png")
    plt.savefig(f"{output_path}/corre_effects/corre_chipt_unit_updata_fit-{fit_type}.pdf")
    print(f"plot correlation mpi2/m_q in --> [{output_path}/corre_effects/corre_chipt_unit_updata_fit-{fit_type}.png]")
    print(general.get_func_name(),":finished successfully!","\n",
                "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<",
                "\n"
    )

    return 0


#-------------------------------------------------------------------------------------------------------------------------------
def plot_chi_relation4F(output_path,para_keys,data_chifit,zc,za,lattice,length,sea_loc,cfg_name_arr):
    print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    def quark2Fpi(p,quark_mass):
        nf=2
        lam = 4 * np.pi * p['F']
        # yv = p['sigma']/(p['F']**2)/(lam**2)*quark_mass       # dimension 100
        ys = p['sigma']/(p['F']**2)/(lam**2)*quark_mass        # dimension 1
        # func = ( 1 - nf/2*(ys+ys)*np.log(ys+ys) + p['a5']*ys + p['a4']*nf*ys  )  #ver1
        func = p['F']*( 1 - nf/2*(ys+ys)*np.log(ys+ys) + p['a5']*ys + p['a4']*nf*ys  )*np.sqrt(2)  #ver: f_\pi
        # (1 + p['cf']*lattice**2 + p['cfl']*np.exp(-pion_mass*length_fm/0.197))
        return func

    def corre_v2s4F(p, v_quark_mass,s_quark_mass,f_pi,lattice):
        nf=2
        lam = 4 * np.pi * p['F']
        lat2Gev = 0.1973/lattice

        yv = p['sigma']/(p['F']**2)/(lam**2)*(v_quark_mass*lat2Gev)       # dimension 100
        ys = p['sigma']/(p['F']**2)/(lam**2)*(s_quark_mass*lat2Gev)       # dimension 100

        # cloop_v_eq_s = ( 1 - nf/2*(ys+ys)*np.log(ys+ys) + p['a5']*ys + p['a4']*nf*ys  )
        cloop_v_eq_s = ( 1 - nf/2*(yv+yv)*np.log(yv+yv) + p['a5']*yv + p['a4']*nf*yv  )
        cloop_v_nq_s = ( 1 - nf/2*(yv+ys)*np.log(yv+ys) + p['a5']*yv + p['a4']*nf*ys  )


        func =  (f_pi*lat2Gev)*cloop_v_eq_s/cloop_v_nq_s   #ver:1
        return func

    def corre_v2s_disp4F(p, v_quark_mass,s_quark_mass,pion_mass,f_pi,lattice,lent):
        nf=2
        lam = 4 * np.pi * p['F']
        lat2Gev = 0.197/lattice
        # print(lent)
        # print(lattice)
        yv = p['sigma']/(p['F']**2)/(lam**2)*(v_quark_mass*lat2Gev)       # dimension 100
        ys = p['sigma']/(p['F']**2)/(lam**2)*(s_quark_mass*lat2Gev)       # dimension 100

        cloop_v_eq_s = ( 1 - nf/2*(yv+yv)*np.log(yv+yv) + p['a5']*yv + p['a4']*nf*yv  )
        cloop_v_nq_s = ( 1 - nf/2*(yv+ys)*np.log(yv+ys) + p['a5']*yv + p['a4']*nf*ys  )

        if fit_type=="a2":
            cor_a=(1 + p['d_a']*lattice**2)
        elif fit_type=="axalpha":
            cor_a=(1 + p['d_alpha']*lattice*alpha)
        elif fit_type=="a2_plus_axalpha":
            cor_a=(1 + p['d_a']*a**2+ p['d_alpha']*lattice*alpha)
        else:
            print(general.get_func_name(), f"there is no {fit_type} case, please check fit_type.")
            raise ValueError

        cdisp = cor_a *( 1 + p['d_l']*np.exp(-pion_mass*lentgh/0.1973) + p['d_s']*(-m_eta_phys**2+(m_eta_sea*lat2Gev)**2) )
        # cdisp = ( 1 + p['cf']*lattice**2 + p['cfl']*np.exp(-pion_mass*lent) )
        # print(-pion_mass*lentgh,pion_mass,len(length),end="")
        # print(-pion_mass*lentgh,end="")

        func =  (f_pi*lat2Gev)*cloop_v_eq_s/cloop_v_nq_s/cdisp
        return func

    # lowencs = pickle.load( open(f"{output_path}/lowencs.pickle",'rb'))
    save_lowencs_path = f"{output_path}/lowencs_fit-{fit_type}.pickle"
    lowencs = pickle.load( open(save_lowencs_path,'rb'))
    print(general.get_func_name(),f"load data [{save_lowencs_path}]")
    nB = len(lowencs['F'])
    err_fac =(nB/(nB-1))**(1/2)

    statistics = len(lowencs['F'])
    err_fac = (statistics/(statistics-1))**(1/2)

    quark_mass_arr = np.linspace(0.0001,0.030,1000)
    data_func_chipt = np.zeros((nB,quark_mass_arr.shape[0]))
    for i in range(nB):
        lowenc={}
        for k in para_keys:
            lowenc[k] = lowencs[k][i]
        data_func_chipt[i,:] = quark2Fpi(lowenc,quark_mass_arr)
    func_chipt = gv.gvar(np.mean(data_func_chipt,axis=0),err_fac*np.std(data_func_chipt,axis=0))


    obser_v2s = np.array([[gv.gvar(0,0)]*3]*11)
    lowenc = {}
    temp = np.zeros(nB)
    for ens in range(11):
        for i in range(3):
            for n in range(nB):
                for k in para_keys:
                    lowenc[k] = lowencs[k][n]
                temp[n] = corre_v2s4F(
                    lowenc,
                    data_chifit[ens][i].m_quark[n]*zc[3*ens+i,n],
                    data_chifit[ens][sea_loc[ens]].m_quark[n]*zc[3*ens+i,n],
                    data_chifit[ens][i].f_pi[n]*za[3*ens+i,n],
                    lattice[3*ens+i][n]
                )
            obser_v2s[ens,i] = gv.gvar(np.mean(temp),err_fac*np.std(temp))
    # print(obser_v2s)

    obser_v2s_disp = np.array([[gv.gvar(0,0)]*3]*11)
    lowenc = {}
    temp = np.zeros(nB)
    for ens in range(11):
        for i in range(3):
            for n in range(nB):
                for k in para_keys:
                    lowenc[k] = lowencs[k][n]
                temp[n] = corre_v2s_disp4F(
                    lowenc,
                    data_chifit[ens][i].m_quark[n]*zc[3*ens+i,n],
                    data_chifit[ens][sea_loc[ens]].m_quark[n]*zc[3*ens+i,n],
                    data_chifit[ens][i].m_pi[n],
                    data_chifit[ens][i].f_pi[n]*za[3*ens+i,n],
                    lattice[3*ens+i][n],
                    lent=length[3*ens+i]
                )
            obser_v2s_disp[ens,i] = gv.gvar(np.mean(temp),err_fac*np.std(temp))
    # print(obser_v2s_disp)


    m_vq     = np.array([[gv.gvar(0,0)]*3]*11)
    err_m_vq = np.array([[0.0]*3]*11)
    m_sq     = np.array([[gv.gvar(0,0)]*3]*11)
    err_m_sq = np.array([[0.0]*3]*11)

    for i in range(11):                         #i ensemble
        for j in range(3):                      #j valance
            lat2Gev         = 0.1973/np.mean(lattice[3*i+j])
            err_m_vq[i][j]  = err_fac*np.std(data_chifit[i][sea_loc[i]].m_quark*zc[3*i+j,:]*zc[3*i+j,:])
            err_m_sq[i][j]  = err_fac*np.std(data_chifit[i][sea_loc[i]].m_quark*zc[3*i+j,:]*zc[3*i+j,:])
            m_vq[i][j]      = gv.gvar(np.mean(data_chifit[i][j].m_quark*zc[3*i+j,:]),err_m_vq[i][j])*lat2Gev
            m_sq[i][j]      = gv.gvar(np.mean(data_chifit[i][sea_loc[i]].m_quark*zc[3*i+j,:]*zc[3*i+j,:]),err_m_sq[i][j])*lat2Gev
    ax=[0]*11
    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    for i in range(11):

        ax[i] =plt.subplot(3,4,i+1)
        size = [0.13,0.1,0.82,0.8]       ##left,buttom, wide ,high
        # ax1 = plt.axes(size)
        ax[i].fill_between(
                        quark_mass_arr,
                        [(a.mean-a.sdev) for a in func_chipt],
                        [(a.mean+a.sdev) for a in func_chipt],
                        alpha=0.3,
                        color="green",
                        label=f"Continuum"
        )

        ax[i].plot(
            quark_mass_arr,
            [(a.mean) for a in func_chipt],
            color="green",
            linewidth=3,linestyle="-",
        )

        ax[i].errorbar([a.mean for a in m_vq[i][:]] ,[a.mean for a in obser_v2s_disp[i,:]],
            yerr=[a.sdev for a in obser_v2s_disp[i,:]],
            ecolor="red",
            linewidth=0 ,elinewidth=3,
            marker='o', markersize=5,color="red",
            label = "corrected",
            capthick=5,                         # Error cap width
            capsize=5,                          # Error cap size
            mew=1,
            linestyle="none",
            fillstyle='none'
            )

        ax[i].errorbar([a.mean for a in m_vq[i][:]] ,[a.mean for a in obser_v2s[i,:]],
            yerr=[a.sdev for a in obser_v2s[i,:]],
            ecolor="blue",
            linewidth=0 ,elinewidth=3,
            marker='s', markersize=5,color="blue",
            label = "non-corrected",
            capthick=5,                         # Error cap width
            capsize=5,                          # Error cap size
            mew=1,
            linestyle="none",
            fillstyle='none'
        )
        # plt.gca().set( ylim=(0.971, 1.30))
        plt.gca().set( xlim=(0, 0.0299))
        if i==10:
            leg = ax[i].legend(loc=(1.3,0.5),
                        frameon=False,
                        fontsize=20)

        plt.grid(False)
        if i==4:
            plt.ylabel(r'$F_{\pi}/F$',fontsize=25,labelpad = 3)	# x-axis title

        if i==9:
            plt.text(0.9,-0.3,r'$m_{q}/GeV$',transform=ax[i].transAxes,fontsize=25)
        # plt.xlabel(r'$m_{q}/GeV$',fontsize=8,labelpad = 3)	# x-axis title

        ax[i].tick_params(axis='both',colors='black'), ## Set axis colors
        ax[i].tick_params( which='major',
            direction='in',
            width=3,length=10,) ## Set major ticks
        ax[i].minorticks_on()    ## Enable minor ticks
        ax[i].tick_params(axis="both",
            which="minor",
            direction="in",
            width=2, length=6)## Set minor ticks
        # plt.yticks(fontsize=30)
        # plt.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
        # plt.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
        # plt.gca().set( xlim=(0, 25))
        # plt.gca().set( ylim=(0, 0.13))

        ## Title
        plt.title(f"{cfg_name_arr[i]}", fontsize=15,
                color = 'black')
        #leg= ax.legend()
        # leg.get_frame().set_edgecolor('b')
        # leg.get_frame().set_linewidth(0.0)
        #plt.legend(loc='best')              #Define legend position; here it indicates upper right

        ax[i].spines['top'].set_color('black')  # Set the 'spine' to black
        ax[i].spines['bottom'].set_color('black')  # Set the 'spine' to black
        ax[i].spines['right'].set_color('black')  # Set the 'spine' to black
        ax[i].spines['left'].set_color('black')  # Set the 'spine' to black

        bwith = 4 # Border width set to 2; setting the width of box as 2
        ax[i].spines['bottom'].set_linewidth(bwith)
        ax[i].spines['left'].set_linewidth(bwith)
        ax[i].spines['top'].set_linewidth(bwith)
        ax[i].spines['right'].set_linewidth(bwith)
        # plt.savefig(f"{output_path}/corre_effects/corre_chipt_{cfg_name_arr[i]}.png")
        # print(f"plot correlation mpi2/m_q in --> \"{output_path}/corre_effects/corre_chipt_{cfg_name_arr[i]}.png\"")
    plt.subplots_adjust(left=0.1,right=0.98,top=0.95, bottom=0.1, wspace=0.3, hspace=0.3)    # wspace horizontal spacing between subplots; hspace is the vertical distance between subplots; left is the position within the figure
    plt.savefig(f"{output_path}/corre_effects/corre_chipt_Fpi.png")
    print(f"plot correlation mpi2/m_q in --> \"{output_path}/corre_effects/corre_chipt_Fpi.png\"")



    #------------------------------------------------------------------
    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    size = [0.13,0.15,0.82,0.8]       ##left,buttom, wide ,high
    ax = plt.axes(size)
    ax.fill_between(
        quark_mass_arr,
        [(a.mean-a.sdev) for a in func_chipt],
        [(a.mean+a.sdev) for a in func_chipt],
        alpha=0.6,
        color="lightgrey",
        label=f"Continuum"
    )
    ax.plot(
        quark_mass_arr,
        [(a.mean) for a in func_chipt],
        color="black",
        linewidth=3,linestyle="-",
            )
    for ens in range(11):
        if (ens<6):
            color = "red"
            mark  = "s"
        elif(ens<10):
            color = "blue"
            mark  = "^"
        else:
            color = "green"
            mark  = "o"

        label = "False"
        if ens==0:
            label=r"$a=0.1053$fm"
            ax.errorbar([a.mean for a in m_vq[ens][:]] ,[a.mean for a in obser_v2s_disp[ens][:]],
                yerr=[a.sdev for a in obser_v2s_disp[ens][:]],
                ecolor=color,
                linewidth=0 ,elinewidth=3,
                marker=mark, markersize=20,color=color,
                label = label,
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
                                )

        elif ens==6:
            label=r"$a=0.0775$fm"
            ax.errorbar([a.mean for a in m_vq[ens][:]] ,[a.mean for a in obser_v2s_disp[ens][:]],
                yerr=[a.sdev for a in obser_v2s_disp[ens][:]],
                ecolor=color,
                linewidth=0 ,elinewidth=3,
                marker=mark, markersize=15,color=color,
                label = label,
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
            )
        elif ens==10:
            label=r"$a=0.0519$fm"
            ax.errorbar([a.mean for a in m_vq[ens][:]] ,[a.mean for a in obser_v2s_disp[ens][:]],
                yerr=[a.sdev for a in obser_v2s_disp[ens][:]],
                ecolor=color,
                linewidth=0 ,elinewidth=3,
                marker=mark, markersize=15,color=color,
                label = label,
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                # fillstyle='none'
            )
        else:
            ax.errorbar(
                [a.mean for a in m_vq[ens][:]] ,[a.mean for a in obser_v2s_disp[ens][:]],
                yerr=[a.sdev for a in obser_v2s_disp[ens][:]],
                ecolor=color,
                linewidth=0 ,elinewidth=3,
                marker=mark, markersize=15,color=color,
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
            )

    plt.gca().set( xlim=(0, 0.0299))
    # plt.gca().set( ylim=(1.001, 1.3))
    leg = ax.legend(loc='upper left',
                    frameon=False,
                    fontsize=25,ncol=2)

    plt.grid(False)
    plt.xlabel(r'$m_{q}$(GeV)',fontsize=35,labelpad = 3)	# x-axis title
    plt.ylabel(r'$f_\pi$(GeV)',fontsize=35,labelpad = 16)	# x-axis title

    ax.tick_params(axis='both',colors='black'), ## Set axis colors
    ax.tick_params( which='major',
        direction='in',
        width=5,length=15) ## Set major ticks
    ax.minorticks_on()    ## Enable minor ticks
    ax.tick_params(axis="both",
        which="minor",
        direction="in",
        width=3, length=10)## Set minor ticks
    plt.xticks(fontsize=30)
    plt.yticks(list((1e-3)*np.linspace(start=130,stop=160,num=4)),fontsize=30)
    # plt.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.gca().set( xlim=(0, 25))
    # plt.gca().set( ylim=(0, 0.13))

    ax.spines['top'].set_color('black')  # Set the 'spine' to black
    ax.spines['bottom'].set_color('black')  # Set the 'spine' to black
    ax.spines['right'].set_color('black')  # Set the 'spine' to black
    ax.spines['left'].set_color('black')  # Set the 'spine' to black

    bwith = 4 # Border width set to 2; setting the width of box as 2
    ax.spines['bottom'].set_linewidth(bwith)
    ax.spines['left'].set_linewidth(bwith)
    ax.spines['top'].set_linewidth(bwith)
    ax.spines['right'].set_linewidth(bwith)
    plt.savefig(f"{output_path}/corre_effects/corre_chipt_F_unit_fit-{fit_type}.png")
    plt.savefig(f"{output_path}/corre_effects/corre_chipt_F_unit_fit-{fit_type}.pdf")
    print(f"plot correlation f_pi in --> \"{output_path}/corre_effects/corre_chipt_F_unit-{fit_type}.png\"")





def plot_chi_relation4F_updata(output_path,
            para_keys,data_chifit,zc,za,lattice,length,sea_loc,cfg_name_arr,sea_loc_s,fit_type):
    print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    def quark2Fpi(p,quark_mass,a,alpha):
        nf=2
        lam = 4 * np.pi * p['F']
        # print(lam)
        # yv = p['sigma']/(p['F']**2)/(lam**2)*quark_mass       # dimension 100
        ys = p['sigma']/(p['F']**2)/(lam**2)*quark_mass        # dimension 1
        # func = ( 1 - nf/2*(ys+ys)*np.log(ys+ys) + p['a5']*ys + p['a4']*nf*ys  )  #ver1

        if fit_type=="a2":
            cor_a=(1 + p['d_a']*a**2)
        elif fit_type=="axalpha":
            cor_a=(1 + p['d_alpha']*a*alpha)
        elif fit_type=="a2_plus_axalpha":
            cor_a=(1 + p['d_a']*a**2+ p['d_alpha']*a*alpha)
        else:
            print(general.get_func_name(), f"there is no {fit_type} case, please check fit_type.")
            raise ValueError
        func = p['F']*( 1 - nf/2*(ys+ys)*np.log(ys+ys) + p['a5']*ys + p['a4']*nf*ys  )*np.sqrt(2)*cor_a
        # func = p['F']*( 1 - nf/2*(ys+ys)*np.log(ys+ys) + p['a5']*ys + p['a4']*nf*ys  )*np.sqrt(2)
        # if fit_type=='a2':
        #     func = p['F']*( 1 - nf/2*(ys+ys)*np.log(ys+ys) + p['a5']*ys + p['a4']*nf*ys  )*np.sqrt(2)*(1+p['d_a']*a**2)  #ver: f_\pi
        # elif fit_type =='a*alpha':
        #     func = p['F']*( 1 - nf/2*(ys+ys)*np.log(ys+ys) + p['a5']*ys + p['a4']*nf*ys  )*np.sqrt(2)*(1+p['cf']*a*alpha)  #ver: f_\pi
        # (1 + p['cf']*lattice**2 + p['cfl']*np.exp(-pion_mass*length_fm/0.197))
        return func

    def corre_v2s4F(p, v_quark_mass,s_quark_mass,f_pi,lattice):
        nf=2
        lam = 4 * np.pi * p['F']
        lat2Gev = 0.1973/lattice

        yv = p['sigma']/(p['F']**2)/(lam**2)*(v_quark_mass*lat2Gev)       # dimension 100
        ys = p['sigma']/(p['F']**2)/(lam**2)*(s_quark_mass*lat2Gev)       # dimension 100

        # cloop_v_eq_s = ( 1 - nf/2*(ys+ys)*np.log(ys+ys) + p['a5']*ys + p['a4']*nf*ys  )
        cloop_v_eq_s = ( 1 - nf/2*(yv+yv)*np.log(yv+yv) + p['a5']*yv + p['a4']*nf*yv  )
        cloop_v_nq_s = ( 1 - nf/2*(yv+ys)*np.log(yv+ys) + p['a5']*yv + p['a4']*nf*ys  )


        func =  (f_pi*lat2Gev)*cloop_v_eq_s/cloop_v_nq_s   #ver:1
        return func

    def corre_v2s_disp4F(p, v_quark_mass,s_quark_mass,pion_mass,f_pi,lattice,lent,m_eta_sea):
        nf=2
        lam = 4 * np.pi * p['F']
        lat2Gev = 0.1973/lattice
        m_eta_phys = 0.68989
        # print(m_eta_sea*lat2Gev)
        yv = p['sigma']/(p['F']**2)/(lam**2)*(v_quark_mass*lat2Gev)       # dimension 100
        ys = p['sigma']/(p['F']**2)/(lam**2)*(s_quark_mass*lat2Gev)       # dimension 100

        cloop_v_eq_s = ( 1 - nf/2*(yv+yv)*np.log(yv+yv) + p['a5']*yv + p['a4']*nf*yv  )
        cloop_v_nq_s = ( 1 - nf/2*(yv+ys)*np.log(yv+ys) + p['a5']*yv + p['a4']*nf*ys  )
        cdisp = ( 1 + p['d_l']*np.exp(-pion_mass*lent) + p['d_s']*( (m_eta_sea*lat2Gev)**2 - m_eta_phys**2) )
        # cdisp        = ( 1 + p['cfl']*np.exp(-pion_mass*lent)-p['cfs']*(m_eta_phys**2-(m_eta_sea*lat2Gev)**2) )
        func =  (f_pi*lat2Gev)*cloop_v_eq_s/cloop_v_nq_s/cdisp
        return func

    save_lowencs_path = f"{output_path}/lowencs_fit-{fit_type}.pickle"
    lowencs = pickle.load( open(save_lowencs_path,'rb'))
    print(general.get_func_name(),f":load data [{save_lowencs_path}]")
    nB = len(lowencs['F'])
    err_fac =(nB/(nB-1))**(1/2)
    statistics = len(lowencs['F'])
    err_fac = (statistics/(statistics-1))**(1/2)

    quark_mass_arr = np.linspace(0.0001,0.040,1000)
    data_func_chipt = np.zeros((nB,quark_mass_arr.shape[0]))
    for i in range(nB):
        lowenc={}
        for k in para_keys:
            lowenc[k] = lowencs[k][i]
        data_func_chipt[i,:] = quark2Fpi(lowenc,quark_mass_arr,a=0,alpha=0)
    func_chipt0 = gv.gvar(np.mean(data_func_chipt,axis=0),err_fac*np.std(data_func_chipt,axis=0))

    for i in range(nB):
        lowenc={}
        for k in para_keys:
            lowenc[k] = lowencs[k][i]
        # data_func_chipt[i,:] = quark2Fpi(lowenc,quark_mass_arr,a=0.10530)
        data_func_chipt[i,:] = quark2Fpi(lowenc,quark_mass_arr,a=0.10530,alpha=0.2397)
    func_chipt1 = gv.gvar(np.mean(data_func_chipt,axis=0),err_fac*np.std(data_func_chipt,axis=0))

    for i in range(nB):
        lowenc={}
        for k in para_keys:
            lowenc[k] = lowencs[k][i]
        # data_func_chipt[i,:] = quark2Fpi(lowenc,quark_mass_arr,a=0.07746)
        data_func_chipt[i,:] = quark2Fpi(lowenc,quark_mass_arr,a=0.07746,alpha=0.2234 )
    func_chipt07 = gv.gvar(np.mean(data_func_chipt,axis=0),err_fac*np.std(data_func_chipt,axis=0))

    for i in range(nB):
        lowenc={}
        for k in para_keys:
            lowenc[k] = lowencs[k][i]
        # data_func_chipt[i,:] = quark2Fpi(lowenc,quark_mass_arr,a=0.05187)
        data_func_chipt[i,:] = quark2Fpi(lowenc,quark_mass_arr,a=0.05187,alpha=0.2035)
    func_chipt05 = gv.gvar(np.mean(data_func_chipt,axis=0),err_fac*np.std(data_func_chipt,axis=0))




    obser_v2s = np.array([[gv.gvar(0,0)]*3]*11)
    lowenc = {}
    temp = np.zeros(nB)
    for ens in range(11):
        for i in range(3):
            for n in range(nB):
                for k in para_keys:
                    lowenc[k] = lowencs[k][n]
                temp[n] = corre_v2s4F(
                    lowenc,
                    data_chifit[ens][i].m_quark[n]*zc[3*ens+i,n],
                    data_chifit[ens][sea_loc[ens]].m_quark[n]*zc[3*ens+i,n],
                    data_chifit[ens][i].f_pi[n]*za[3*ens+i,n],
                    lattice[3*ens+i][n]
                )
            obser_v2s[ens,i] = gv.gvar(np.mean(temp),err_fac*np.std(temp))

    obser_v2s_disp = np.array([[gv.gvar(0,0)]*3]*11)
    lowenc = {}
    temp = np.zeros(nB)
    for ens in range(11):
        for i in range(3):
            for n in range(nB):
                for k in list(lowencs.keys()):
                    lowenc[k] = lowencs[k][n]
                temp[n] = corre_v2s_disp4F(
                        lowenc,
                        data_chifit[ens][i].m_quark[n]*zc[3*ens+i,n],
                        data_chifit[ens][sea_loc[ens]].m_quark[n]*zc[3*ens+i,n],
                        data_chifit[ens][i].m_pi[n],
                        data_chifit[ens][i].f_pi[n]*za[3*ens+i,n],
                        lattice[3*ens+i][n],
                        lent=length[3*ens+i],
                        m_eta_sea=data_chifit[ens][3+sea_loc_s[ens]].m_pi[n]
                    )
            obser_v2s_disp[ens,i] = gv.gvar(np.mean(temp),err_fac*np.std(temp))
    # print(obser_v2s_disp)


    m_vq     = np.array([[gv.gvar(0,0)]*3]*11)
    err_m_vq = np.array([[0.0]*3]*11)
    m_sq     = np.array([[gv.gvar(0,0)]*3]*11)
    err_m_sq = np.array([[0.0]*3]*11)



    for i in range(11):                         #i ensemble
        for j in range(3):                      #j valance
            lat2Gev         = 0.1973/np.mean(lattice[3*i+j])
            err_m_vq[i][j]  = err_fac*np.std(data_chifit[i][sea_loc[i]].m_quark*zc[3*i+j,:]*zc[3*i+j,:])
            err_m_sq[i][j]  = err_fac*np.std(data_chifit[i][sea_loc[i]].m_quark*zc[3*i+j,:]*zc[3*i+j,:])
            m_vq[i][j]      = gv.gvar(np.mean(data_chifit[i][j].m_quark*zc[3*i+j,:]),err_m_vq[i][j])*lat2Gev
            m_sq[i][j]      = gv.gvar(np.mean(data_chifit[i][sea_loc[i]].m_quark*zc[3*i+j,:]*zc[3*i+j,:]),err_m_sq[i][j])*lat2Gev
    ax=[0]*11
    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    for i in range(11):

        ax[i] =plt.subplot(3,4,i+1)
        size = [0.13,0.1,0.82,0.8]       ##left,buttom, wide ,high
        # ax1 = plt.axes(size)
        ax[i].fill_between(
                        quark_mass_arr,
                        [(a.mean-a.sdev) for a in func_chipt0],
                        [(a.mean+a.sdev) for a in func_chipt0],
                        alpha=0.3,
                        color="green",
                        label=f"Continuum"
        )

        ax[i].plot(
            quark_mass_arr,
            [(a.mean) for a in func_chipt0],
            color="green",
            linewidth=3,
            linestyle="-",
        )

        ax[i].errorbar([a.mean for a in m_vq[i][:]] ,[a.mean for a in obser_v2s_disp[i,:]],
            yerr=[a.sdev for a in obser_v2s_disp[i,:]],
            ecolor="red",
            linewidth=0 ,elinewidth=3,
            marker='o', markersize=5,color="red",
            label = "corrected",
            capthick=5,                         # Error cap width
            capsize=5,                          # Error cap size
            mew=1,
            linestyle="none",
            fillstyle='none'
            )

        ax[i].errorbar([a.mean for a in m_vq[i][:]] ,[a.mean for a in obser_v2s[i,:]],
            yerr=[a.sdev for a in obser_v2s[i,:]],
            ecolor="blue",
            linewidth=0 ,elinewidth=3,
            marker='s', markersize=5,color="blue",
            label = "non-corrected",
            capthick=5,                         # Error cap width
            capsize=5,                          # Error cap size
            mew=1,
            linestyle="none",
            fillstyle='none'
                )
        plt.gca().set( ylim=(0.115, 0.165))
        plt.gca().set( xlim=(0, 0.04))
        if i==10:
            leg = ax[i].legend(loc=(1.3,0.5),
                        frameon=False,
                        fontsize=20)

        plt.grid(False)
        if i==4:
            plt.ylabel(r'$F_{\pi}/F$',fontsize=25,labelpad = 3)	# x-axis title

        if i==9:
            plt.text(0.9,-0.3,r'$m_{q}/GeV$',transform=ax[i].transAxes,fontsize=25)
        # plt.xlabel(r'$m_{q}/GeV$',fontsize=8,labelpad = 3)	# x-axis title
        #plt.xticks(size = 9,rotation = 30)# Rotate x-axis tick labels

        ax[i].tick_params(axis='both',colors='black'), ## Set axis colors
        ax[i].tick_params( which='major',
            direction='in',
            width=3,length=10,) ## Set major ticks
        ax[i].minorticks_on()    ## Enable minor ticks
        ax[i].tick_params(axis="both",
            which="minor",
            direction="in",
            width=2, length=6)## Set minor ticks
        # plt.xticks(fontsize=30)
        # plt.yticks(fontsize=30)
        # plt.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
        # plt.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes

        ## Title
        plt.title(f"{cfg_name_arr[i]}", fontsize=15,
                color = 'black')
        #leg= ax.legend()
        # leg.get_frame().set_edgecolor('b')
        # leg.get_frame().set_linewidth(0.0)
        #plt.legend(loc='best')              #Define legend position; here it indicates upper right

        ax[i].spines['top'].set_color('black')  # Set the 'spine' to black
        ax[i].spines['bottom'].set_color('black')  # Set the 'spine' to black
        ax[i].spines['right'].set_color('black')  # Set the 'spine' to black
        ax[i].spines['left'].set_color('black')  # Set the 'spine' to black

        bwith = 4 # Border width set to 2; setting the width of box as 2
        ax[i].spines['bottom'].set_linewidth(bwith)
        ax[i].spines['left'].set_linewidth(bwith)
        ax[i].spines['top'].set_linewidth(bwith)
        ax[i].spines['right'].set_linewidth(bwith)
        # plt.savefig(f"{output_path}/corre_effects/corre_chipt_{cfg_name_arr[i]}.png")
        # print(f"plot correlation mpi2/m_q in --> \"{output_path}/corre_effects/corre_chipt_{cfg_name_arr[i]}.png\"")
    plt.subplots_adjust(left=0.1,right=0.98,top=0.95, bottom=0.1, wspace=0.3, hspace=0.3)    # wspace horizontal spacing between subplots; hspace is the vertical distance between subplots; left is the position within the figure
    plt.savefig(f"{output_path}/corre_effects/corre_chipt_Fpi_fit-{fit_type}.png")
    print(general.get_func_name(),f":plot correlation f_\pi in --> \"{output_path}/corre_effects/corre_chipt_Fpi_fit-{fit_type}.png\"")



    #------------------------------------------------------------------
    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    size = [0.13,0.15,0.82,0.8]       ##left,buttom, wide ,high
    ax = plt.axes(size)


    ax.fill_between(
                    quark_mass_arr,
                    [(a.mean-a.sdev) for a in func_chipt1],
                    [(a.mean+a.sdev) for a in func_chipt1],
                    alpha=0.2,
                    color="red",
                    # label=f"Continuum"
    )
    ax.plot(
        quark_mass_arr,
        [(a.mean) for a in func_chipt1],
        color="red",
        linewidth=3,linestyle=":",
        # label=r"$a=0.1053{\rm fm}$"
    )

    ax.fill_between(
        quark_mass_arr,
        [(a.mean-a.sdev) for a in func_chipt07],
        [(a.mean+a.sdev) for a in func_chipt07],
        alpha=0.2,
        color="blue",
        # label=f"Continuum"
    )


    ax.plot(
        quark_mass_arr,
        [(a.mean) for a in func_chipt07],
        color="blue",
        linewidth=3,linestyle="-.",
        # label=r"$a=0.0775{\rm fm}$"
    )

    ax.fill_between(
        quark_mass_arr,
        [(a.mean-a.sdev) for a in func_chipt05],
        [(a.mean+a.sdev) for a in func_chipt05],
        alpha=0.2,
        color="green",
        # label=f"Continuum"
    )
    ax.plot(
        quark_mass_arr,
        [(a.mean) for a in func_chipt05],
        color="green",
        linewidth=3,linestyle="--",
    #     label=r"$a=0.0519{\rm fm}$"
    )

    ax.fill_between(
        quark_mass_arr,
        [(a.mean-a.sdev) for a in func_chipt0],
        [(a.mean+a.sdev) for a in func_chipt0],
        alpha=0.6,
        color="lightgrey",
    )
    ax.plot(
        quark_mass_arr,
        [(a.mean) for a in func_chipt0],
        color="black",
        linewidth=3,linestyle="-",
        label=f"Continuum"
    )
    m_l_path = f"{output_path}/m_l_sol_fit-{fit_type}.pickle"
    m_l_sol_boots = pickle.load(open(m_l_path,'rb'))
    print(m_l_sol_boots)
    m_q_phys = func_statistics(m_l_sol_boots)
    print(general.get_func_name(),f":load the quark mass boostrap samples from {m_l_sol_boots}, physical quark mass is {m_q_phys}")
    # ax.fill_betweenx(
    #         np.linspace(0.1,0.2,100),
    #         (m_q_phys.mean-m_q_phys.sdev)*np.ones(100),
    #         (m_q_phys.mean+m_q_phys.sdev)*np.ones(100),
    #         alpha=0.5,
    #         # color="dimgrey",
    #         color="yellow",
    #         label=r"physical $m_q$"
    # )

    # ff_pi_exp = gv.gvar("0.13041(20)")
    # ax.fill_between(
    #         np.linspace(0.0,0.4,100),
    #         (ff_pi_exp.mean+ff_pi_exp.sdev)*np.ones(100),
    #         (ff_pi_exp.mean-ff_pi_exp.sdev)*np.ones(100),
    #         alpha=0.5,
    #         color="violet",
    #         label=r"Exprimental $f_{\pi}$"
    # )


    for ens in range(11):
        if (ens<6):
            color = "red"
            mark  = "s"
        elif(ens<10):
            color = "blue"
            mark  = "^"
        else:
            color = "green"
            mark  = "o"

        label = "False"
        if ens==0:
            label=r"$a=0.1053$fm"
            ax.errorbar([a.mean for a in m_vq[ens][:]] ,[a.mean for a in obser_v2s_disp[ens][:]],
                yerr=[a.sdev for a in obser_v2s_disp[ens][:]],
                ecolor=color,
                linewidth=0 ,elinewidth=3,
                marker=mark, markersize=10,color=color,
                label = label,
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
                                )

        elif ens==6:
            label=r"$a=0.0775$fm"
            ax.errorbar(
                [a.mean for a in m_vq[ens][:]] ,[a.mean for a in obser_v2s_disp[ens][:]],
                yerr=[a.sdev for a in obser_v2s_disp[ens][:]],
                ecolor=color,
                linewidth=0 ,elinewidth=3,
                marker=mark, markersize=10,color=color,
                label = label,
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                fillstyle='none'
            )
        elif ens==10:
            label=r"$a=0.0519$fm"
            ax.errorbar([a.mean for a in m_vq[ens][:]] ,[a.mean for a in obser_v2s_disp[ens][:]],
                yerr=[a.sdev for a in obser_v2s_disp[ens][:]],
                ecolor=color,
                linewidth=0 ,elinewidth=3,
                marker=mark, markersize=10,color=color,
                label = label,
                capthick=5,                         # Error cap width
                capsize=5,                          # Error cap size
                mew=1,
                linestyle="none",
                # fillstyle='none'
            )
        else:
            ax.errorbar([a.mean for a in m_vq[ens][:]] ,[a.mean for a in obser_v2s_disp[ens][:]],
                    yerr=[a.sdev for a in obser_v2s_disp[ens][:]],
                    ecolor=color,
                    linewidth=0 ,elinewidth=3,
                    marker=mark, markersize=10,color=color,
                    capthick=5,                         # Error cap width
                    capsize=5,                          # Error cap size
                    mew=1,
                    linestyle="none",
                    fillstyle='none'
            )

    leg = ax.legend(
        loc='best',
        frameon=False,
        fontsize=25,ncol=1
    )

    plt.grid(False)
    plt.xlabel(r'$m_{q}$(GeV)',fontsize=35,labelpad = 3)	# x-axis title
    plt.ylabel(r'$f_\pi$(GeV)',fontsize=35,labelpad = 16)	# x-axis title

    ax.tick_params(axis='both',colors='black'), ## Set axis colors
    ax.tick_params( which='major',
        direction='in',
        width=5,length=15) ## Set major ticks
    ax.minorticks_on()    ## Enable minor ticks
    ax.tick_params(axis="both",
        which="minor",
        direction="in",
        width=3, length=10)## Set minor ticks
    plt.xticks(numpy.linspace(start=0.0,stop=0.04,num=5),fontsize=30)
    plt.yticks(numpy.linspace(start=0.12,stop=0.16,num=5),fontsize=30)
    plt.gca().set( ylim=(0.115, 0.165))
    plt.gca().set( xlim=(0, 0.04))
    # plt.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
    # plt.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes

    ax.spines['top'].set_color('black')  # Set the 'spine' to black
    ax.spines['bottom'].set_color('black')  # Set the 'spine' to black
    ax.spines['right'].set_color('black')  # Set the 'spine' to black
    ax.spines['left'].set_color('black')  # Set the 'spine' to black

    bwith = 4 # Border width set to 2; setting the width of box as 2
    ax.spines['bottom'].set_linewidth(bwith)
    ax.spines['left'].set_linewidth(bwith)
    ax.spines['top'].set_linewidth(bwith)
    ax.spines['right'].set_linewidth(bwith)
    plt.savefig(f"{output_path}/corre_effects/corre_chipt_F_unit_updata_fit-{fit_type}.png")
    plt.savefig(f"{output_path}/corre_effects/corre_chipt_F_unit_updata_fit-{fit_type}.pdf")
    print(general.get_func_name(),f":plot correlation f_\pi in --> \"{output_path}/corre_effects/corre_chipt_F_unit_updata_fit-{fit_type}.png\"")

    print(general.get_func_name(),":finished successfully!","\n",
                "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<",
                "\n"
        )
    return 0
######################################################################################################################










##plot mp vs quark mass
def solve_physical_quark_mass(output_path,para_keys,fit_type,paras_path):        #-------------------------------------------------------------------------------------------------------------------------------
    from scipy.interpolate import interp1d
    print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")

    lowencs = pickle.load( open(paras_path,'rb'))
    # print("solve_physical_quark_mass\n",lowencs)
    for k in list(lowencs):
        print(k,":",statistics(lowencs[k]))
        if (k=='sigma'):
            print('sigma^(1/3):',statistics(numpy.array([a**(1/3) for a in  lowencs[k] ])))
    m_pi_phy = 0.13498



    def pi2qm(qm):
        nf=2
        lam = 4 * np.pi * p['F']
        y = p['sigma']/(p['F']**2)/(lam**2)*qm
        return m_pi_phy - np.sqrt(
                2*y*lam**2*(1+2/nf*y*np.log(2*y) + 2*y*(2*p['a8']-p['a5']) + 2*y*nf*(2*p['a6']-p['a4']))
        )

    m_l_sol = np.array([0.0]*4000)
    from scipy.optimize import fsolve
    p = {}
    for i in range(len(lowencs[para_keys[0]])):
        for k in para_keys:
            p[k] = lowencs[k][i]
        m_l_sol[i] = fsolve(pi2qm,[0.0035])
    pickle.dump(m_l_sol,open(f"{output_path}/m_l_sol_fit-{fit_type}.pickle","wb"))
    print(general.get_func_name(),f":save boostrap samples m_l_sol to [{output_path}/m_l_sol_fit-{fit_type}.pickle] ")
    general.cprint(general.get_func_name(),f":quark mass from solve equations:",1000*gv.gvar(np.mean(m_l_sol),np.std(m_l_sol)),"MeV")
    #------------------------




    m_q  = np.linspace(3.0,4.0,100)/1000
    m_pi_boost = []
    def quark2pi(p,quark_mass):
        nf=2
        lam = 4 * np.pi * p['F']
        y = p['sigma']/(p['F']**2)/(lam**2)*quark_mass
        m_pi =np.sqrt(
                2*y*lam**2*(1+2/nf*y*np.log(2*y) + 2*y*(2*p['a8']-p['a5']) + 2*y*nf*(2*p['a6']-p['a4']))
                        )
        return  m_pi




    lowenc={}
    for i in range(len(lowencs[para_keys[0]])):
        for k in para_keys:
            lowenc[k] = lowencs[k][i]
        m_pi_boost.append(quark2pi(lowenc,m_q))
    m_pi_boost=np.array(m_pi_boost)
    m_pi = np.array([gv.gvar(0,0)]*m_pi_boost.shape[1])
    for i in range(m_pi_boost.shape[1]):
        m_pi[i] = gv.gvar(
            np.mean(m_pi_boost[:,i]), (4000/3999)**(1/2)*np.std(m_pi_boost[:,i])
        )
    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    size = [0.13,0.1,0.82,0.8]       ##left,buttom, wide ,high
    ax_m_q = plt.axes(size)
    # print(m_pi)
    ax_m_q.fill_between(
        1000*m_q,
        [1000*(a.mean-a.sdev) for a in m_pi],
        [1000*(a.mean+a.sdev) for a in m_pi],
        alpha=0.3,
        color="red",
        label="$\chi$PT"
    )



    f_up   = interp1d( np.array([(a.mean+a.sdev) for a in m_pi]), m_q)
    f_down = interp1d( np.array([(a.mean-a.sdev) for a in m_pi]), m_q)

    m_q_down = f_up(m_pi_phy)
    m_q_up   = f_down(m_pi_phy)
    print(general.get_func_name(), ":light quark mass from interp :",1000*gv.gvar((m_q_down+m_q_up)/2,(m_q_down-m_q_up)/2))
    pickle.dump(gv.gvar((m_q_down+m_q_up)/2,(m_q_down-m_q_up)/2),open(f"{output_path}/m_q_phys_fit-{fit_type}.pickle",'wb'))
    print(general.get_func_name(),f":save physcal light quark mass to [{output_path}/m_q_phys_fit-{fit_type}.pickle]")
    ax_m_q.plot(
        np.linspace(3,4.0,100),[1000*m_pi_phy for i in range(100)], color='black',
        linewidth=3,linestyle="--",
        label=r"physical $\pi^0$ mass"
    )
    ax_m_q.fill_betweenx(
        np.linspace(125,145,100),
        1000*m_q_down*np.ones(100),
        1000*m_q_up*np.ones(100),
        alpha=0.3,
        color="blue",
        label=f"physical $m_q$",
        hatch="/"
    )


    plt.gca().set( ylim=(127, 144))
    plt.gca().set( xlim=(3.201, 3.89))

    leg = ax_m_q.legend(loc='upper left',
                frameon=False,
                fontsize=30)

    plt.grid(False)
    plt.ylabel(r'$m_{\pi}$(MeV)',fontsize=30,labelpad = 3)	# x-axis title
    plt.xlabel(r'$m_{q}$(MeV)',fontsize=30,labelpad = 3)	# x-axis title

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
    save_fig_path =f"{output_path}/physical_qm_fit-{fit_type}.png"
    plt.savefig(save_fig_path)
    print(f"plot physical pion mass and quark mass in [{save_fig_path}]")
    print(general.get_func_name(),":finished successfully!","\n",
                "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<",
                "\n"
        )
    return 0



def solve_physical_Fpi(output_path,para_keys,fit_type,paras_path ):     #-------------------------------------------------------------------------------------------------------------------------------
    from scipy.interpolate import interp1d
    def quark2Fpi(p,quark_mass):
        nf=2
        lam = 4 * np.pi * p['F']
        y = p['sigma']/(p['F']**2)/(lam**2)*quark_mass
        ff_pi =p['F']*(1-nf*y*np.log(2*y)+p['a5']*y+p['a4']*nf*y)
        return  ff_pi


    print("\n",general.get_func_name(),": begin ","\n",">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")

    lowencs = pickle.load( open(paras_path,'rb'))
    print(general.get_func_name(),f"read the paras [{paras_path}]")

    quark_path = f"{output_path}/m_l_sol_fit-{fit_type}.pickle"
    m_l_sol_boots = pickle.load(open(quark_path,'rb'))
    print(general.get_func_name(), f":load quark mass from [{quark_path}]")

    m_q  = np.linspace(3.0,4.0,100)/1000
    ff_pi_boost = []
    lowenc={}
    fpi_sol = numpy.zeros(len(lowencs[para_keys[0]]))
    for i in range(len(lowencs[para_keys[0]])):
        for k in para_keys:
            lowenc[k] = lowencs[k][i]
        ff_pi_boost.append(quark2Fpi(lowenc,m_q))
        fpi_sol[i] = quark2Fpi(lowenc,m_l_sol_boots[i])

    ff_pi_boost=np.array(ff_pi_boost)
    ff_pi = np.array([gv.gvar(0,0)]*ff_pi_boost.shape[1])
    for i in range(ff_pi_boost.shape[1]):
        ff_pi[i] = gv.gvar(
            np.mean(ff_pi_boost[:,i]), (4000/3999)**(1/2)*np.std(ff_pi_boost[:,i])
        )

    m_q_phys =  statistics(m_l_sol_boots)

    finter_up   = interp1d(m_q, np.array([(a.mean+a.sdev) for a in ff_pi]))
    finter_down = interp1d(m_q, np.array([(a.mean-a.sdev) for a in ff_pi]) )
    ff_pi_up   = finter_up(m_q_phys.mean+m_q_phys.sdev)
    ff_pi_down = finter_down(m_q_phys.mean-m_q_phys.sdev)
    ff_pi_phys = gv.gvar((ff_pi_up+ff_pi_down)/2,(ff_pi_up-ff_pi_down)/2)

    print(general.get_func_name(),":interp way get physical pion decay constant F_pi=",ff_pi_phys,"f_pi=",ff_pi_phys*(2**(0.5)))
    general.cprint(general.get_func_name(),
        ": we get the physical F_pi is", statistics(fpi_sol),
        ";f_pi is ",  statistics(fpi_sol) *2**0.5,
        ";F_pi/F is ",statistics( fpi_sol/np.array(lowencs['F'])),
        ";F is ",     statistics(np.array(lowencs['F']))
    )

    pickle.dump(fpi_sol,open(f"{output_path}/F_pi_sol_fit-{fit_type}.pickle","wb"))
    print(general.get_func_name(),f":save F_pi to [{output_path}/F_pi_sol_fit-{fit_type}.pickle]")
    # print( statistics( fpi_sol/np.array(lowencs['F'])))
    # print(f"solve_physical_quark_mass: save  m_l_sol to [{output_path}/m_l_sol_fit-{fit_type}.pickle] ")
    # print("solve_physical_quark_mass:quark mass from solve equation:",1000*gv.gvar(np.mean(m_l_sol),np.std(m_l_sol)),"MeV")

    # print("physical pion decay constant F_pi=",ff_pi_phys)
    plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
    size = [0.13,0.1,0.82,0.8]       ##left,buttom, wide ,high
    ax_m_q = plt.axes(size)


    ax_m_q.fill_betweenx(
            np.linspace(88,100,100),
            1000*(m_q_phys.mean-m_q_phys.sdev)*np.ones(100),
            1000*(m_q_phys.mean+m_q_phys.sdev)*np.ones(100),
            alpha=0.5,
            # color="dimgrey",
            color="yellow",
            label=r"physical $m_q$"
    )

    ax_m_q.fill_between(
        1000*m_q,
        [1000*(a.mean-a.sdev) for a in ff_pi],
        [1000*(a.mean+a.sdev) for a in ff_pi],
        alpha=0.2,
        color="blue",
        label=f"Continuum"
    )
    ff_pi_exp = gv.gvar("0.13041(20)")*(1/2)**(1/2)
    ax_m_q.fill_between(
                    1000*m_q,
                    1000*ff_pi_up*np.ones(100),
                    1000*ff_pi_down*np.ones(100),
                    alpha=0.5,
                    color="green",
                    label=r"physical $F_{\pi}$ from LQCD, interp"
    )
    ax_m_q.fill_between(
                    1000*m_q,
                    1000*(statistics(fpi_sol).mean-statistics(fpi_sol).sdev)*np.ones(100),
                    1000*(statistics(fpi_sol).mean+statistics(fpi_sol).sdev)*np.ones(100),
                    alpha=0.5,
                    color="black",
                    label=r"physical $F_{\pi}$ from LQCD, Boost"
    )
    ax_m_q.fill_between(
            1000*m_q,
            1000*(ff_pi_exp.mean+ff_pi_exp.sdev)*np.ones(100),
            1000*(ff_pi_exp.mean-ff_pi_exp.sdev)*np.ones(100),
            alpha=0.3,
            color="red",
            label=r"Exprimental $F_{\pi}$"
    )

    plt.ylabel(r'$F_{\pi}/MeV$',fontsize=30,labelpad = 3)	# x-axis title
    plt.xlabel(r'$m_{q}/MeV$',fontsize=30,labelpad = 3)	# x-axis title
    plt.gca().set( ylim=(88.1, 95))
    plt.gca().set( xlim=(3.001, 3.9))
    plt.gca().set( ylim=(89.1, 94.9))
    # plt.gca().set( xlim=(0, 0.0299))

    leg = ax_m_q.legend(loc='upper left',
                frameon=False,
                fontsize=20)

    plt.grid(False)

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

    ax_m_q.spines['top'].set_color('black')  # Set the 'spine' to black
    ax_m_q.spines['bottom'].set_color('black')  # Set the 'spine' to black
    ax_m_q.spines['right'].set_color('black')  # Set the 'spine' to black
    ax_m_q.spines['left'].set_color('black')  # Set the 'spine' to black

    bwith = 4 # Border width set to 2; setting the width of box as 2
    ax_m_q.spines['bottom'].set_linewidth(bwith)
    ax_m_q.spines['left'].set_linewidth(bwith)
    ax_m_q.spines['top'].set_linewidth(bwith)
    ax_m_q.spines['right'].set_linewidth(bwith)

    save_fig_path =f"{output_path}/physical_F_pi_fit-{fit_type}.png"
    plt.savefig(save_fig_path)
    print( general.get_func_name(), f"plot physical F_pi vs quark mass in [{save_fig_path}]" )

    print(general.get_func_name(),":finished successfully!","\n",
        "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<",
        "\n"
    )
    return 0
