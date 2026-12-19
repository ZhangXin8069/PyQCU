import include.include_general as general
import numpy as np,numpy
import random
import gvar as gv,gvar

def read_loop_txt(*para,**k_para):
    inp = {}
    inp['loop_path']    = str("0")
    inp['b']        = int(0)
    inp['lmax']     = int(0)
    all_para = list(para) + list(k_para.values())
    inp = general.pass_para(inp,all_para)

    data_loop = numpy.zeros((inp['lmax']+1),dtype=complex)
    data_list = [ line.split() for line in open(inp['loop_path'],"r")]
    for il in range(inp['lmax']):
        if int(data_list[il][0]) == inp['b']:
            if int(data_list[il][1]) == il:
                data_loop[il] = float(data_list[il][2])+float(data_list[il][3])*1j
                # data_loop[il] = float(data_list[il][3])
            else:
                print(general.get_func_name,"l is not wanted.")
                raise ValueError
        else: 
            print(general.get_func_name,"b is not wanted.")
            raise ValueError
    return data_loop


# filepath =  "/home/huzhch/Applications/LQCD_analysis/soft_function/input/1.beta6.20_mu-0.2770_ms-0.2400_L24x72/wilson_loop/10000/wilson_loop_b1_lmax8"
# read_loop_txt(filepath)


class Wiloop:
    def _ini_(self):
        self.lmax = 0
        self.bmax = 0 
        self.ori_data = 0
        return 0
    
    def initail_with_arr(self,comm,cfg_num,lmax,bmax,arr_3d):
        rank = comm.Get_rank()
        root = (rank==0)

        self.lmax = lmax
        self.bmax = bmax
        self.cfg_num = cfg_num
        if root:
            if list(arr_3d.shape) == [cfg_num,lmax+1,bmax+1]:
                self.ori_data = arr_3d
            else:
                print("arr does has right shape")
                exit()
        else:
            self.ori_data=None
        return 0

    def get_cfg_list(self,comm,*para,**k_para):
        rank = comm.Get_rank()
        mpisize = comm.Get_size()
        root = (rank==0)
            ##### parameter#####
        inp = {}
        inp['cfg_list'] = list([0])
        all_para = list(para)+list(k_para.values())
        if root:
            inp_para = general.pass_para(inp,all_para)
        self.cfg_list = inp['cfg_list']
        return 0

    def bootstrop(self,comm,seed,nb):
        rank    = comm.Get_rank()
        root = (rank==0)
        mpisize = comm.Get_size()
        self.bootstrop = numpy.zeros((nb,self.lmax+1,self.bmax+1,2)) if root else None
        if root:
            random.seed(seed)
            random_arr = np.array([[0]*self.cfg_num]*nb)
            for i in range(nb):
                for j in range(self.cfg_num):
                    random_arr[i,j] = random.randint(0,self.cfg_num-1)

            for i in range(nb):
                for j in range(self.cfg_num):
                    self.bootstrop[i] += self.ori_data[int( random_arr[i,j] )]/self.cfg_num
            # print(self.bootstrop)
            self.bar_boots = gvar.gvar(numpy.mean(self.bootstrop,axis=0),numpy.std(self.bootstrop,axis=0))
            # print(numpy.mean(self.bootstrop,axis=0)[2,:,0])
            # print(numpy.std(self.bootstrop,axis=0)[2,:,0])
            print(self.bar_boots[2,:,0])
        else:
            self.bar_boots = None
        return 0