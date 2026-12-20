# from mpi4py import MPI
import numpy as np,numpy
import math
# import matplotlib.pyplot as plt
# plt.switch_backend('Agg')
import include.include_object as object
import gvar as gv, gvar
import pickle
from timeit import default_timer as timer
import warnings
import include.include_general as general
import include.hadspec.include_fit_E0 as fit
# import .include_resample as resample
from . import include_resample as resample
import include.include_object




class QuasiPdf:

    def __init__(self, cfg_size:list, c2, c3,tsep,zlink,p,infor):
        self.nx = cfg_size[0]
        self.nt = cfg_size[3]
        if not ( len(c2.shape)==2 and len(c3.shape)==2 ):   #cfg,time
            print("Error: data dimension wrong.")
            raise ValueError
        self.c2 = c2    #
        self.c3 = c3
        self.tsep = tsep
        self.zlink = zlink
        self.cfg_num = self.c2.shape[0]
        self.p = p
        self.infor = infor
        self.infor.update({"cfg_num":self.cfg_num})
        self.infor.update({"tsep":self.tsep})
        self.infor.update({"zlink":self.zlink})
        self.infor.update({"p":self.p})

    def jack(self):
        self.jackC2 = resample.jackknife(self.c2,0)   #jack,time
        self.jackC3 = resample.jackknife(self.c3,0)   #jack,time
        temp = numpy.ones_like(self.jackC2)
        for ic in range(self.cfg_num): temp[ic,:] = temp[ic,:] * self.jackC2[ic,self.tsep]
        self.jackR32 = self.jackC3[:,:]/temp
        return 0

    def boost( self ,nB,seed):
        self.jackC2 = resample.boost(c2,0,nB,seed)
        self.jackC3 = resample.boost(c3,0,nB,seed)
        temp = numpy.ones_like(self.jackC2)
        for ic in range(nB):
            temp[ic,:] = temp[ic,:] * self.jackC2[ic,self.tsep]
        self.jackR32 = self.jackC3/temp

    def save_self(self,path):
        file_name = f"QuasiPdf_{self.infor['cfg_name']}_zlink{self.zlink}_tsep{self.tsep}_P{self.p}.pkl"
        file_path = f"{path}/{file_name}"
        pickle.dump(self,open(file_path,"wb"))
        print(general.get_func_name(),f"save QuasiPdf to [{file_path}]")
        return 0

class C2:

    def __init__(self, cfg_size:list, c2, hadron:str,infor:list):
        self.nx = cfg_size[0]
        self.nt = cfg_size[3]
        if not ( len(c2.shape)==2 ):   #cfg,time
            print("Error: data dimension wrong.")
            raise ValueError
        self.c2 = c2
        self.cfg_num = self.c2.shape[0]
        self.infor = infor
        self.infor.update({"cfg_num":self.cfg_num})
        self.hadron = hadron

    def jack(self):
        self.jackC2 = resample.jackknife(self.c2,0)         #jack,time
        return 0

    def save_self(self,path,key):
        file_name = f"C2_{self.hadron}_{self.infor['cfg_name']}_P{self.p}_{key}.pkl"
        pickle.dump(self,open(f"{path}/{file_name}","wb"))
        print(general.get_func_name(),"save C2_dist")
        return 0

    def meff_log(self,tcut):
        """
            this is function for effective mass of 1-D date.
        """
        import numpy as np
        def statis(data,efac,axis):
            import gvar
            return  gvar.gvar(
                        numpy.mean(     numpy.real(data) ,axis=axis),
                        efac*numpy.std( numpy.real(data) ,axis=axis)
                    )

        c2 = self.jackC2[:,:tcut]
        print(c2.shape)
        m_eff_log = np.zeros((self.cfg_num,tcut-1))
        for ic in range(self.cfg_num):
            m_eff_log[ic] = np.log(c2[ic,0:-1]/c2[ic,1:] )

        return statis(m_eff_log,self.cfg_num**0.5,0)


class C2_GEVP:

    def __init__(self, cfg_size:list, c2,dimGEVP, hadron:str,infor:list):
        self.nx = cfg_size[0]
        self.nt = cfg_size[3]
        if not ( len(c2.shape)==4 ):                #cfg,time
            print("Error: data dimension wrong.")
            raise ValueError
        self.c2 = c2
        self.cfg_num = self.c2.shape[0]
        self.infor = infor
        self.infor.update({"cfg_num":self.cfg_num})
        self.hadron = hadron
        self.dimGEVP = dimGEVP

    def jack(self):
        self.jackC2 = resample.jackknife(self.c2,0)         #jack,time
        return 0

    def save_self(self,path,key):
        file_name = f"C2_{self.hadron}_{self.infor['cfg_name']}_P{self.p}_{key}.pkl"
        pickle.dump(self,open(f"{path}/{file_name}","wb"))
        print(general.get_func_name(),"save C2_dist")
        return 0

    def diag(self):
        self.eigV = numpy.zeros((self.cfg_num,self.nt,self.dimGEVP),dtype=complex)

        weight = numpy.zeros((10,10))
        for i in range(10):
            for j in range(10):
                weight[i,j] = 10*((i+1)*(j+1))**0.5

        for ic in range(self.cfg_num):
            for it in range(self.nt):
                # print(self.jackC2[ic,it]/weight)
                # exit()
                eigenvalues, eigenvectors = numpy.linalg.eig(self.jackC2[ic,it]/weight  )
                self.eigV[ic,it] = eigenvalues
        return 0

    def diag_shiftT(self,n,dim,tcut):
        """
            [
                c(t)    , c(t+1)  , ...  , c(t+j)
                c(t+1)  , c(t+2)  , ...  , c(t+j+1)
                c(t+2)  , c(t+3)  , ...  , c(t+j+1)
                '...    , ...     , ...  , ...
                c(t+j)  , c(t+j-1), ...  , c(t+2j)
            ]
        """
        assert tcut<self.nt
        import numpy as np
        c2 = numpy.zeros((self.cfg_num,tcut,dim,dim),dtype=complex)
        for ic in range(self.cfg_num):
            for it in range(tcut):
                for row in range(dim):
                    for col in range(dim):
                        c2[ic,it,row,col] =  self.jackC2[ic,it+row+col,n,n]

        eigV = numpy.zeros((self.cfg_num,tcut,dim),dtype=complex)
        for ic in range(self.cfg_num):
            for it in range(tcut):
                eigenvalues, eigenvectors = numpy.linalg.eig(c2[ic,it])
                eigV[ic,it] = eigenvalues
        return eigV


    def meff(self,c2,tcut):
        """
            this is function for effective mass of 1-D date.
        """
        import numpy as np
        def statis(data,efac,axis):
            import gvar
            return  gvar.gvar(
                        numpy.mean(     numpy.real(data) ,axis=axis),
                        efac*numpy.std( numpy.real(data) ,axis=axis)
                    )
        m_eff_log = np.zeros((self.cfg_num,tcut-1))
        for ic in range(self.cfg_num):
            m_eff_log[ic] = np.log(c2[ic,0:-1]/c2[ic,1:] )
        return statis(m_eff_log,self.cfg_num**0.5,0)


    def meff_GEVP(self,tcut,n):
        c2 = self.eigV[:,:tcut,n]
        return self.meff(c2,tcut)

    def meff_ori(self,tcut,n):
        c2 = self.jackC2[:,:tcut,n,n]
        return self.meff(c2,tcut)








class QuarkLoop:

    def __init__(self, cfg_size:list, c2,qloop,tsep, hadron:str):
        self.nx = cfg_size[0]
        self.nt = cfg_size[3]
        if not ( len(c2.shape)==2 ):                #cfg,time
            print("Error: data dimension wrong.")
            raise ValueError
        self.c2    = c2
        self.qloop = qloop
        self.cfg_num = self.c2.shape[0]
        self.hadron = hadron
        self.tsep   = tsep

    def statis(self,data,efac,axis):
            import gvar
            return  gvar.gvar(
                        numpy.mean(     numpy.real(data) ,axis=axis),
                        efac*numpy.std( numpy.real(data) ,axis=axis)
                    )


    def jack(self):
        self.jackC2 = resample.jackknife(self.c2,0)            #jack,time
        self.jackQl = resample.jackknife(self.qloop,0)         #jack,time
        self.jackQl_aveT = resample.jackknife(numpy.mean(self.qloop,axis=1),0)         #jack,time
        return 0

    # def correlation(self):
    #     self.ratio = numpy.zeros((self.cfg_num,self.nt),dtype=complex)
    #     for tsrc in range(self.nt):
    #         tsink = (tsrc + self.tsep) % self.nt
    #         c3    = numpy.zeros((self.cfg_num,self.nt),dtype=complex)
    #         for ic in range(self.cfg_num):
    #             c3[ic] = -(
    #                 ((self.qloop[ic]  - numpy.mean(self.qloop,axis=0))
    #                 *
    #                 (self.c2[ic,tsrc] - numpy.mean(self.c2[:,tsrc],axis=0)))
    #             )
    #         c3 = numpy.roll(c3,shift=-tsrc,axis=1)
    #         jackC3 = resample.jackknife(c3,0)
    #         jackC2 = resample.jackknife(self.c2[:,tsrc],0)
    #         for ic in range(self.cfg_num):  self.ratio[ic] = self.ratio[ic]  +  jackC3[ic] / jackC2[ic] /self.nt
    #     # print(self.statis(self.ratio,self.cfg_num**0.5,0))

    #     return self.statis(numpy.real(self.ratio),self.cfg_num**0.5,0),self.statis(numpy.imag(self.ratio),self.cfg_num**0.5,0)

    def correlation(self):
        self.ratio = numpy.zeros((self.cfg_num,self.nt),dtype=complex)

        c3    = numpy.zeros((self.cfg_num,self.nt,self.nt),dtype=complex)
        c3_ave= numpy.zeros((self.cfg_num,self.nt),dtype=complex)
        for tsrc in range(self.nt):
            tsink = (tsrc + self.tsep) % self.nt
            for ic in range(self.cfg_num):
                c3[ic,tsrc] = -(
                    ((self.qloop[ic]  - numpy.mean(self.qloop,axis=0))
                    *
                    (self.c2[ic,tsrc] - numpy.mean(self.c2[:,tsrc],axis=0)))
                )
        for tsrc in range(self.nt): c3_ave += numpy.roll(c3[:,tsrc,:],shift=-tsrc,axis=1)

        c2_ave = numpy.sum(self.c2,axis=1)

        jackC3 = resample.jackknife(c3_ave,0)
        jackC2 = resample.jackknife(c2_ave,0)
        for ic in range(self.cfg_num):  self.ratio[ic] += jackC3[ic] / jackC2[ic]
        # print(self.statis(self.ratio,self.cfg_num**0.5,0))

        return self.statis(numpy.real(self.ratio),self.cfg_num**0.5,0),self.statis(numpy.imag(self.ratio),self.cfg_num**0.5,0)




class QuasiPdf_dist:

    def __init__(self, cfg_size:list, c2, c3,tsep,infor):
        self.nx = cfg_size[0]
        self.nt = cfg_size[3]
        if not ( len(c2.shape)==2 and len(c3.shape)==3 ):   #cfg,eig,time
            print("Error: data dimension wrong.")
            raise ValueError
        self.c2 = c2    #
        self.c3 = c3
        self.tsep = tsep
        self.cfg_num = self.c3.shape[0]
        self.eigmax  = self.c2.shape[1]
        self.c3 = c3.reshape(self.cfg_num,tsep+1)
        self.infor = infor
        self.infor.update({"cfg_num":self.cfg_num})
        self.infor.update({"tsep":self.tsep})
        self.infor.update({"eigmax":self.eigmax})


    def get_jack(self,c2,c3):
        self.jackC2 = c2
        self.jackC3 = c3
        self.jackR32 = numpy.zeros_like(self.jackC2)
        for ic in range(self.cfg_num): self.jackR32[ic] = self.jackC3[ic] / self.jackC2[ic,self.tsep]
        return 0

    def jack(self):
        self.jackC2 = resample.jackknife(self.c2,0)   #jack,time
        self.jackC3 = resample.jackknife(self.c3,0)   #jack,eig,time
        temp = numpy.ones_like(self.jackC3)
        # print(self.jackC2.shape)
        # print(temp.shape)
        self.jackR32 = numpy.zeros_like(self.jackC2)
        for ic in range(self.cfg_num):
            self.jackR32[ic] = self.jackC3[ic] / self.jackC2[ic,self.tsep]
        # for ic in range(self.cfg_num):
        #     for ie in range(0,1):
        #         temp[ic,:] = temp[ic,:] * self.jackC2[ic,self.tsep]
        # self.jackR32 = self.jackC3[:,:,:]/temp
        return 0

    def bootstrop( self ,nB,seed=0):
        self.nB = nB
        self.jackC2 = resample.bootstrop(self.c2,0,nB,seed)
        self.jackC3 = resample.bootstrop(self.c3,0,nB,seed)
        print(self.jackC3.shape)
        self.jackR32 = numpy.zeros_like(self.jackC2)
        for ic in range(nB):
            self.jackR32[ic] = self.jackC3[ic] / self.jackC2[ic,self.tsep]
        # self.jackR32 = self.jackC3/self.jackC2
        return 0

    def save_self(self,path):
        file_name = f"QUasiPdf_dist_{self.infor['cfg_name']}_zlink{self.zlink}_tsep{self.tsep}_P{self.p}.pkl"
        pickle.dump(self,open(f"{path}/{file_name}","wb"))
        print(general.get_func_name(),"save QuasiPdf_dist")
        return 0

class c4_dist:

    def __init__(self, cfg_size:list, c2, c4,tsep,infor):
        self.nx = cfg_size[0]
        self.nt = cfg_size[3]
        if not ( len(c2.shape)==2 and len(c4.shape)==2 ):   #cfg,eig,time
            print("Error: data dimension wrong.")
            raise ValueError
        self.c2 = c2    #
        self.c4 = c4
        self.tsep = tsep
        self.cfg_num = self.c2.shape[0]
        self.eigmax  = self.c2.shape[1]
        # self.c4 = c4.reshape(self.cfg_num,self.nt)
        self.infor = infor
        self.infor.update({"cfg_num":self.cfg_num})
        self.infor.update({"tsep":self.tsep})
        self.infor.update({"eigmax":self.eigmax})


    def get_jack(self,c2,c4):
        self.jackC2 = c2
        self.jackC3 = c4
        self.jackR32 = numpy.zeros_like(self.jackC2)
        for ic in range(self.cfg_num):
            self.jackR32[ic] = self.jackC3[ic] / self.jackC2[ic,self.tsep]
        return 0

    def jack(self):
        self.jackC2 = resample.jackknife(self.c2,0)   #jack,time
        self.jackC4 = resample.jackknife(self.c4,0)   #jack,eig,time
        temp = numpy.ones_like(self.jackC4)
        print(self.jackC2.shape)
        print(temp.shape)
        self.jackR42 = numpy.zeros_like(self.jackC4)
        for ic in range(self.cfg_num):
            self.jackR42[ic] = self.jackC4[ic] / self.jackC2[ic,self.tsep]
        return 0

    def bootstrop( self ,nB,seed=0):
        self.nB = nB
        self.jackC2 = resample.bootstrop(self.c2,0,nB,seed)
        self.jackC3 = resample.bootstrop(self.c3,0,nB,seed)
        print(self.jackC3.shape)
        self.jackR32 = numpy.zeros_like(self.jackC2)
        for ic in range(nB):
            self.jackR32[ic] = self.jackC3[ic] / self.jackC2[ic,self.tsep]
        # self.jackR32 = self.jackC3/self.jackC2
        return 0

    def save_self(self,path):
        file_name = f"QUasiPdf_dist_{self.infor['cfg_name']}_zlink{self.zlink}_tsep{self.tsep}_P{self.p}.pkl"
        pickle.dump(self,open(f"{path}/{file_name}","wb"))
        print(general.get_func_name(),"save QuasiPdf_dist")
        return 0






# def main():

#     # comm = MPI.COMM_WORLD
#     # rank = comm.Get_rank()
#     # mpisize = comm.Get_size()
#     cfg_name = "beta6.20_mu-0.2770_ms-0.2400_L24x72"
#     data_folder = f"./output/{cfg_name}/qspdf_pi/"


#     output = "./analysis/"
#     general.mk_outpath(output)

#     eig_max = 100
#     # tseq = 20
#     # tseq_list = ['10','15','20','25','30']
#     tseq_list = [10,12,14,16,18,20]
#     print(tseq_list)
#     # tseq_list = [10,20]
#     list_file ="./list_folder/beta6.20_mu-0.2770_ms-0.2400_L24x72.list"
#     cfg_list = [ line.strip("\n") for line in open(list_file,"r")]
#     print("cfg_list: ",cfg_list)
#     cfg_num = len(cfg_list)
#     Nt = 72
#     eig_max = 100
#     t_len = 72

#     def read_data(tseq):
#         twopt   = numpy.zeros( ( cfg_num,eig_max,t_len ),dtype=complex )
#         threept = numpy.zeros( (cfg_num, eig_max,t_len ),dtype=complex )
#         ic = -1
#         z = 0
#         for cfg in cfg_list:
#             ic = ic+1
#             twopt[ic]   = pickle.load(open(f'{data_folder}/{cfg}/Pion_2pt_QuasiPdf_cfg{cfg}_P000_eig{eig_max}.pkl','rb'))
#             threept[ic] = pickle.load(open(f'{data_folder}/{cfg}/Pion_3pt_cfg{cfg}_P000_Zlink{z}_tseq{tseq}_eig{eig_max}.pkl','rb'))
#         return twopt,threept

#     # for tseq in tseq_list:
#     def ratio(tseq):
#         twopt,threept = read_data(tseq)
#         jack_two   = resample.jackknife(twopt,0)   #jack,eig,time
#         jack_three = resample.jackknife(threept,0) #jack,eig,time
#         jack_ratio = numpy.zeros( (cfg_num, eig_max), dtype=complex )

#         eig_num_arr = numpy.array(range(1,101))
#         for ic in range(cfg_num):
#             jack_ratio[ic] = numpy.mean( jack_three[ic,:,1:tseq] ,axis=1 )/(jack_two[ic,:,tseq])
#         # print(jack_ratio.shape)  #jack, eig
#         bar_ratio = gvar.gvar(numpy.mean(jack_ratio,axis=0),cfg_num**0.5*numpy.std(jack_ratio,axis=0))
#         print(bar_ratio)
#         return bar_ratio

#     def ratio_allt(tseq):
#         twopt,threept = read_data(tseq)
#         jack_two   = resample.jackknife(twopt,0)   #jack,eig,time
#         jack_three = resample.jackknife(threept,0) #jack,eig,time
#         # jack_ratio = numpy.zeros( (cfg_num, eig_max), dtype=complex )
#         jack_ratio = numpy.zeros_like(jack_three)

#         eig_num_arr = numpy.array(range(1,101))
#         for ic in range(cfg_num):
#             jack_ratio[ic] = jack_three[ic,:,:]/(jack_two[ic,:,tseq])
#         # print(jack_ratio.shape)  #jack, eig
#         bar_ratio = gvar.gvar(numpy.mean(jack_ratio,axis=0),cfg_num**0.5*numpy.std(jack_ratio,axis=0))
#         # print(bar_ratio)
#         return bar_ratio


#     def jack_3pt_2pt(tseq):
#         twopt,threept = read_data(tseq)
#         jack_two   = resample.jackknife(twopt,0)   #jack,time
#         jack_three = resample.jackknife(threept,0) #jack,eig,time
#         return jack_two,jack_three

#     def jack_2pt(tseq):
#         twopt,threept = read_data(tseq)
#         jack_two      = resample.jackknife(twopt,0)   #jack,time
#         return jack_2pt

#     def effeE():

#         two,three = read_data(10)
#         tpc = include.include_object.Correlator()
#         tpc.initail_with_2Darr( size=[24,24,24,72], arr_2D_re=two.real, arr_2D_im=two.imag)

#         tpc.ave_fwd_bcwd(comm,symmetry=0)
#         tpc.resample_type = "Jackknife"
#         tpc.jackknife(comm)

#         tpc.eff_mass(comm,30,'arcch')
#         print("effective mass:\n",tpc.meff.eff_mass)
#         eff_mass = tpc.meff.eff_mass
#         time     =numpy.array(range(eff_mass.shape[0]))

#         return time,eff_mass

#     # print("twopt:\n",twopt)
#     # # three_eigen =  numpy.array([numpy.means(threept[eig,1:tseq],axis=1) ])
#     # three_eigen =  numpy.mean(threept[:,1:tseq],axis=1)
#     # print(three_eigen)
#     # eig_num_arr = numpy.array(range(1,101))
#     # print(eig_num_arr)
#     # print(three_eigen/eig_num_arr)
#     # print(three_eigen/eig_num_arr/twopt[11]*100)

#     def core_plot_ratio():
#         plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
#         colors=["black","red","violet","blue","green","blue","palegreen","cyan","darkorchid","violet"]
#         markers=["o","<","x","+",">","s","v","star"]
#         size = [0.13,0.1,0.82,0.8]                                                  ##left,buttom, wide ,high
#         ax1 = plt.axes(size)

#         def plot_delt():
#             x =  numpy.array(range(1,101))
#             # y = three_eigen/eig_num_arr/twopt[11]*100
#             # ax1.plot(
#             #     x,y,
#             #     linewidth=0 ,
#             #     marker=markers[im], markersize=6,color=colors[im],
#             #     label = f'$t_{seq}={tseq}$',
#             #     fillstyle='none'
#             # )

#             # x = numpy.array(range(twopt[im].shape[0]))
#             y =    numpy.array([bar_ratio[ie].mean for ie in range(100)])
#             yerr = numpy.array([bar_ratio[ie].sdev for ie in range(100)])
#             # yerr =  numpy.array( [twopt[im][i].sdev for i in range(twopt[im].shape[0])])
#             ax1.errorbar(
#                 x,y,yerr,
#                 ecolor=colors[im],
#                 linewidth=0 ,elinewidth=3,
#                 marker=markers[im], markersize=10,color=colors[im],
#                 label = f'$t_s={tseq}$',
#                 capthick=5,                         # Error cap width
#                 capsize=5,                          # Error cap size
#                 mew=1,
#                 linestyle="none",
#                 fillstyle='none'
#             )
#         im = -1
#         for tseq in tseq_list:
#             im = im + 1
#             bar_ratio = ratio(tseq)
#             plot_delt()

#         # plt.yscale('log')
#         plt.grid(False)
#         plt.xlabel(r'$N_{e}$',fontsize=30,labelpad = 3)	# x-axis title
#         plt.ylabel(r'$q(x)$',fontsize=30,labelpad = 3)	# x-axis title
#         ax1.tick_params(axis='both',colors='black'), ## Set axis colors
#         ax1.tick_params( which='major',
#             direction='in',
#             width=3,length=10,) ## Set major ticks
#         ax1.minorticks_on()    ## Enable minor ticks
#         ax1.tick_params(axis="both",
#             which="minor",
#             direction="in",
#             width=2, length=6)## Set minor ticks
#         plt.xticks(fontsize=30)
#         plt.yticks(fontsize=30)
#         ax1.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
#         ax1.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
#         # plt.gca().set( xlim=(0, 100))
#         # plt.gca().set( ylim=(0.91,1.01 ))

#         plt.title(
#             r"Pion $C_{3pt}/C_{2pt}$",fontsize=30,color = 'black'
#         )

#         #leg= ax.legend()
#         # leg.get_frame().set_edgecolor('b')
#         # leg.get_frame().set_linewidth(0.0)
#         leg = ax1.legend(
#             loc='best',frameon=False,fontsize=25,ncol=4,
#         )
#         # leg = ax1.legend(
#         #     loc=(0.03,0.2  ),frameon=false,fontsize=20,ncol=2,
#         # )
#         ax1.spines['top'].set_color('black')  # Set the 'spine' to black
#         ax1.spines['bottom'].set_color('black')  # Set the 'spine' to black
#         ax1.spines['right'].set_color('black')  # Set the 'spine' to black
#         ax1.spines['left'].set_color('black')  # Set the 'spine' to black

#         bwith = 4 # Border width set to 2; setting the width of box as 2
#         ax1.spines['bottom'].set_linewidth(bwith)
#         ax1.spines['left'].set_linewidth(bwith)
#         ax1.spines['top'].set_linewidth(bwith)
#         ax1.spines['right'].set_linewidth(bwith)
#         fig_save = f"./{output}/qusipdf_dis_eig.pdf"
#         plt.savefig(fig_save)
#         print(f"save Twopt figure to [{fig_save}]")
#         return 0
#     # core_plot()


#     def core_plot_2pt_3pt(tsnk):
#         plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
#         colors=["black","red","violet","blue","green","blue","palegreen","cyan","darkorchid","violet"]
#         markers=["o","<","x","+",">","s","v","star"]
#         size = [0.13,0.1,0.82,0.8]                                                  ##left,buttom, wide ,high
#         ax1 = plt.axes(size)

#         def plot_delt(x,y,z,r):
#             # x =  numpy.array(range(1,101))
#             # y = three_eigen/eig_num_arr/twopt[11]*100
#             # ax1.plot(
#             #     x,y,
#             #     linewidth=0 ,
#             #     marker=markers[im], markersize=6,color=colors[im],
#             #     label = f'$t_{seq}={tseq}$',
#             #     fillstyle='none'
#             # )

#             # x = numpy.array(range(twopt[im].shape[0]))
#             print(y)
#             mean =    numpy.array([y[ie].mean for ie in range(eig_max)])
#             err  =    numpy.array([y[ie].sdev for ie in range(eig_max)])
#             # yerr =  numpy.array( [twopt[im][i].sdev for i in range(twopt[im].shape[0])])
#             im = 0
#             ax1.errorbar(
#                 x,mean,err,
#                 ecolor=colors[im],
#                 linewidth=0 ,elinewidth=3,
#                 marker=markers[im], markersize=10,color=colors[im],
#                 label = r'$C_{2pt}^n$',
#                 capthick=5,                         # Error cap width
#                 capsize=5,                          # Error cap size
#                 mew=1,
#                 linestyle="none",
#                 fillstyle='none'
#             )

#             print(z)
#             mean =    numpy.array([z[ie].mean for ie in range(eig_max)])
#             err  =    numpy.array([z[ie].sdev for ie in range(eig_max)])
#             # yerr =  numpy.array( [twopt[im][i].sdev for i in range(twopt[im].shape[0])])
#             im = im+1
#             ax1.errorbar(
#                 x,mean,err,
#                 ecolor=colors[im],
#                 linewidth=0 ,elinewidth=3,
#                 marker=markers[im], markersize=10,color=colors[im],
#                 label = r'$C_{3pt}^n$',
#                 capthick=5,                         # Error cap width
#                 capsize=5,                          # Error cap size
#                 mew=1,
#                 linestyle="none",
#                 fillstyle='none'
#             )

#             print(r)
#             mean =    numpy.array([r[ie].mean for ie in range(eig_max)])
#             err  =    numpy.array([r[ie].sdev for ie in range(eig_max)])
#             # yerr =  numpy.array( [twopt[im][i].sdev for i in range(twopt[im].shape[0])])
#             im = im +1
#             ax1.errorbar(
#                 x,mean,err,
#                 ecolor=colors[im],
#                 linewidth=0 ,elinewidth=3,
#                 marker=markers[im], markersize=10,color=colors[im],
#                 label = r'$C_{3pt}/C_{2pt}$',
#                 capthick=5,                         # Error cap width
#                 capsize=5,                          # Error cap size
#                 mew=1,
#                 linestyle="none",
#                 fillstyle='none'
#             )


#         jack_2pt,jack_3pt = jack_3pt_2pt(tsnk)
#         x = numpy.array(range(100))+ 1
#         n_arr = numpy.array([[ [ n+1  for i in range(Nt)]  for n in range(eig_max)] for j in range(cfg_num)])
#         jack_2pt =  jack_2pt/n_arr
#         jack_3pt =  jack_3pt/n_arr


#         two_ne   =   numpy.array([ [jack_2pt[cfg,eig,tsnk]/jack_2pt[cfg,-1,tsnk]  for eig in range(eig_max)] for cfg in range(cfg_num)  ])   #cfg,eig,time
#         y        =   gvar.gvar( numpy.mean( two_ne,axis=0), cfg_num**0.5*numpy.std(two_ne,axis=0))
#         three_ne   =   numpy.array([ [ numpy.mean(jack_3pt[cfg,eig,1:tsnk])/jack_2pt[cfg,-1,tsnk]  for eig in range(eig_max)] for cfg in range(cfg_num)  ])   #cfg,eig,time
#         z          =   gvar.gvar( numpy.mean( three_ne,axis=0), cfg_num**0.5*numpy.std(three_ne,axis=0))

#         ratio      = numpy.array([ [ numpy.mean(jack_3pt[cfg,eig,1:tsnk])/jack_2pt[cfg,eig,tsnk]  for eig in range(eig_max)] for cfg in range(cfg_num)  ])   #cfg,eig,timenumpy.array()
#         r          =   gvar.gvar( numpy.mean( ratio,axis=0), cfg_num**0.5*numpy.std(ratio,axis=0))

#         plot_delt(x,y,z,r)
#         # exit()

#         # z = numpy.mean(three[:,1:tsnk],axis=1)/n_arr
#         # r = numpy.mean(three[:,1:tsnk],axis=1)/two[:,tsnk]



#         # im = im + 1
#         # bar_ratio = ratio(tseq)
#         # plot_delt()

#         # plt.yscale('log')
#         plt.grid(False)
#         plt.xlabel(r'$N_{e}$',fontsize=30,labelpad = 3)	# x-axis title
#         plt.ylabel(r'$q(x)$',fontsize=30,labelpad = 3)	# x-axis title
#         ax1.tick_params(axis='both',colors='black'), ## Set axis colors
#         ax1.tick_params( which='major',
#             direction='in',
#             width=3,length=10,) ## Set major ticks
#         ax1.minorticks_on()    ## Enable minor ticks
#         ax1.tick_params(axis="both",
#             which="minor",
#             direction="in",
#             width=2, length=6)## Set minor ticks
#         plt.xticks(fontsize=30)
#         plt.yticks(fontsize=30)
#         ax1.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
#         ax1.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
#         plt.gca().set( xlim=(0, 100))
#         plt.gca().set( ylim=(0.4,1.2 ))

#         plt.title(
#             f"Pion $t_s =${tsnk}",fontsize=30,color = 'black'
#         )

#         #leg= ax.legend()
#         # leg.get_frame().set_edgecolor('b')
#         # leg.get_frame().set_linewidth(0.0)
#         leg = ax1.legend(
#             loc='best',frameon=False,fontsize=25,ncol=1,
#         )
#         # leg = ax1.legend(
#         #     loc=(0.03,0.2  ),frameon=false,fontsize=20,ncol=2,
#         # )
#         ax1.spines['top'].set_color('black')  # Set the 'spine' to black
#         ax1.spines['bottom'].set_color('black')  # Set the 'spine' to black
#         ax1.spines['right'].set_color('black')  # Set the 'spine' to black
#         ax1.spines['left'].set_color('black')  # Set the 'spine' to black

#         bwith = 4 # Border width set to 2; setting the width of box as 2
#         ax1.spines['bottom'].set_linewidth(bwith)
#         ax1.spines['left'].set_linewidth(bwith)
#         ax1.spines['top'].set_linewidth(bwith)
#         ax1.spines['right'].set_linewidth(bwith)
#         fig_save = f"./{output}/qusipdf_2pt-3pt_t{tsnk}.png"
#         plt.savefig(fig_save)
#         print(f"save Twopt figure to [{fig_save}]")
#     # core_plot()
#         return 0




#     def core_plot_effE():
#         plt.figure(figsize=(15, 10), dpi=140)  # Set figure size
#         colors=["black","red","violet","blue","green","blue","palegreen","cyan","darkorchid","violet"]
#         markers=["o","<","x","+",">","s","v","star"]
#         size = [0.13,0.1,0.82,0.8]                                                  ##left,buttom, wide ,high
#         ax1 = plt.axes(size)

#         def plot_delt():
#             time,effE = effeE()
#             x = time
#             y    = numpy.array( [effE[i].mean for i in range(effE.shape[0])]  )
#             yerr = numpy.array( [effE[i].sdev for i in range(effE.shape[0])]  )
#             ax1.errorbar(
#                 x,y,yerr,
#                 ecolor=colors[im],
#                 linewidth=0 ,elinewidth=3,
#                 marker=markers[im], markersize=15,color=colors[im],
#                 label = f'$P={mom}$',
#                 capthick=5,                         # Error cap width
#                 capsize=5,                          # Error cap size
#                 mew=1,
#                 linestyle="none",
#                 fillstyle='none'
#             )

#         im = -1
#         for mom in [0]:
#             im = im +1
#             plot_delt()

#         # plt.yscale('log')
#         plt.grid(False)
#         plt.xlabel(r'$t(a)$',fontsize=30,labelpad = 3)	# x-axis title
#         plt.ylabel(r'$aE_{\rm eff}$',fontsize=30,labelpad = 3)	# x-axis title
#         ax1.tick_params(axis='both',colors='black'), ## Set axis colors
#         ax1.tick_params( which='major',
#             direction='in',
#             width=3,length=10,) ## Set major ticks
#         ax1.minorticks_on()    ## Enable minor ticks
#         ax1.tick_params(axis="both",
#             which="minor",
#             direction="in",
#             width=2, length=6)## Set minor ticks
#         plt.xticks(fontsize=30)
#         plt.yticks(fontsize=30)
#         ax1.xaxis.set_tick_params(pad=8)     #Distance between ticks and axes
#         ax1.yaxis.set_tick_params(pad=8)     #Distance between ticks and axes
#         plt.gca().set( xlim=(0, 30))
#         plt.gca().set( ylim=(0.1,0.25 ))

#         # plt.title(
#         #     r"Pion ",fontsize=30,color = 'black'
#         # )

#         #leg= ax.legend()
#         # leg.get_frame().set_edgecolor('b')
#         # leg.get_frame().set_linewidth(0.0)
#         # leg = ax1.legend(
#         #     loc='best',frameon=False,fontsize=25,ncol=1,
#         # )
#         # leg = ax1.legend(
#         #     loc=(0.03,0.2  ),frameon=false,fontsize=20,ncol=2,
#         # )
#         ax1.spines['top'].set_color('black')  # Set the 'spine' to black
#         ax1.spines['bottom'].set_color('black')  # Set the 'spine' to black
#         ax1.spines['right'].set_color('black')  # Set the 'spine' to black
#         ax1.spines['left'].set_color('black')  # Set the 'spine' to black

#         bwith = 4 # Border width set to 2; setting the width of box as 2
#         ax1.spines['bottom'].set_linewidth(bwith)
#         ax1.spines['left'].set_linewidth(bwith)
#         ax1.spines['top'].set_linewidth(bwith)
#         ax1.spines['right'].set_linewidth(bwith)
#         fig_save = f"{output}/eff_pion.png"
#         # f"{output_link}/Twopt_{cfg_name}_P{mom}_ds{ds}_m{mq}_psk.pkl"
#         plt.savefig(fig_save)
#         print(f"save Twopt figure to [{fig_save}]")
#     # effeE()
#     # core_plot_effE()
#     # core_plot()
#     # twopt,threept = read_data(12)
#     # print(twopt.shape)
#     # print(twopt[0,-1,:])
#     # print(threept[0,-1,:])
#     # jack_2pt,jack_3pt = jack_3pt_2pt(36)
#     # print(jack_2pt)
#     # bar_two =   gvar.gvar(numpy.mean(jack_2pt,axis=0),cfg_num**0.5*numpy.std(jack_2pt,axis=0))
#     # bar_three = gvar.gvar(numpy.mean(jack_3pt,axis=0),cfg_num**0.5*numpy.std(jack_3pt,axis=0))
#     # print(bar_two[-1,36])
#     # print(bar_three[-1,:])
#     # threept = numpy.mean(jack_3pt[:,-1,1:36],axis=1) - numpy.mean(jack_3pt[:,-1,37:71],axis=1)
#     # print()
#     # for tsnk in tseq_list:
#     #     core_plot_2pt_3pt(tsnk)   # print(gvar.gvar(numpy.mean(jack_3pt,axis=0),cfg_num**0.5*numpy.std(jack_3pt,axis=0)))
#     core_plot_ratio()




#     return 0

















# if __name__ == '__main__':
#     main()
