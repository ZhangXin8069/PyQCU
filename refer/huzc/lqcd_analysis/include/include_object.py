import numpy as np,numpy
import gvar as gv
import inspect
from include.MPI.include_MPI_tool import MPI_task_distribution
import include.include_general as general
from include import MPI_init,MPI_gather_np


#-------------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------
class Correlator:
    def _ini_(self):
        self.keys                = ''
        self.input_path          = ''
        self.numf                = 0
        self.size                = 0
        self.cfunc_re            = 0
        self.cfunc_im            = 0
        self.jack_cfunc_re       = 0
        self.jack_cfunc_im       = 0
        self.bar_cfunc_re        = 0
        self.bar_cfunc_im        = 0
        self.btstrp_cfunc_re     = 0
        self.bar_btstrp_cfunc_re = 0
        self.btstrp_cfunc_im     = 0
        self.im_btstrp_cfunc_im  = 0
        self.resample_type       = ''
        return 0

    def initial(self,mpi_comm, keys, cfg_list, size,input_path):
        rank    = mpi_comm.Get_rank()
        mpisize = mpi_comm.Get_size()
        if rank==0:
            self.keys       = keys
            self.size       = size
            self.cfg_list   = cfg_list
            self.numf       = len(cfg_list)
            self.input_path = input_path

        task = MPI_task_distribution(len(cfg_list),mpisize)
        temp_cfg_list = cfg_list[task[rank][0]:(task[rank][-1]+1)]
        [cfunc_re, cfunc_im, numf] = read2pt(input_path, temp_cfg_list, keys, size)
        if rank == 0:
            self.cfunc_re = cfunc_re
            self.cfunc_im = cfunc_im
            for process in range(1, mpisize):
                if (task[process] != 'none'):
                    self.cfunc_re = np.concatenate((self.cfunc_re,mpi_comm.recv(source=process, tag=0)),axis=0)
                    self.cfunc_im = np.concatenate((self.cfunc_im,mpi_comm.recv(source=process, tag=1)),axis=0)
        elif rank!=0:
            mpi_comm.send( cfunc_re, dest=0, tag=0 )
            mpi_comm.send( cfunc_im, dest=0, tag=1 )
        return 0
    #------------------------------------------------------------------------
    def initail_with_2Darr(self,size,arr_2D_re,arr_2D_im):
        self.size = size
        self.numf = arr_2D_re.shape[0]
        if(int(self.size[3]) != int(arr_2D_re.shape[1])):
            print("initail_with_arr:",f"time size {self.size[3]} don't equal to arr_2D_re {arr_2D_re.shape[1]}" )
            exit()
        self.cfunc_re = arr_2D_re
        self.cfunc_im = arr_2D_im
        return 0

    #------------------------------------------------------------------------
    def ave_fwd_bcwd(self,mpi_comm, symmetry):
        rank    = mpi_comm.Get_rank()
        mpisize = mpi_comm.Get_size()
        if rank==0:
            tf = self.size[3]//2

            cfunc_fwd_re = self.cfunc_re[: , 0:tf+1]                              #0:36
            cfunc_bwd_re = self.cfunc_re[: , tf:][:,::-1]                         # 71:36   slice of a slice
            cfunc_ave_re = (cfunc_fwd_re[:,1:] + (-1)**symmetry*cfunc_bwd_re[:,0:])/2
            self.cfunc_re[:,1:tf+1] = cfunc_ave_re
            self.cfunc_re[:,tf:]    = cfunc_ave_re[:,::-1]

            cfunc_fwd_im = self.cfunc_im[: , 0:tf+1]                              #0:36
            cfunc_bwd_im = self.cfunc_im[: , tf:][:,::-1]                         # 71:36   slice of a slice
            cfunc_ave_im = (cfunc_fwd_im[:,1:] + (-1)**symmetry*cfunc_bwd_im[:,0:])/2
            cfunc_im_temp = numpy.zeros_like(self.cfunc_im)
            cfunc_im_temp[:,1:tf+1] = cfunc_ave_im
            cfunc_im_temp[:,tf:]    = cfunc_ave_im[:,::-1]
            # self.cfunc_im[:,1:tf+1] = cfunc_ave_im
            # self.cfunc_im[:,tf:]    = cfunc_ave_im[:,::-1]
            self.cfunc_im = cfunc_im_temp

            # del tf, cfunc_fwd_re, cfunc_bwd_re, cfunc_fwd_im, cfunc_bwd_im
        return 0

    #------------------------------------------------------------------------
    def jackknife(self):
        comm,mpisize,rank = MPI_init(1)
        mpi_comm = comm
        self.resample_type = "Jackknife"
        rank    = mpi_comm.Get_rank()
        mpisize = mpi_comm.Get_size()
        #for real part
        if rank==0:
            temp_bar_cfunc_re = np.sum(self.cfunc_re,axis=0)/self.numf
            self.jack_cfunc_re = ( temp_bar_cfunc_re * self.numf - self.cfunc_re )/(self.numf-1)
            temp_err_bar_data_re = np.sqrt(self.numf-1)*np.std(self.jack_cfunc_re,axis=0)

            self.bar_cfunc_re = np.array([gv.gvar(404.0,404.0)]*self.size[3])
            for i in range(self.size[3]):
                self.bar_cfunc_re[i]= gv.gvar(temp_bar_cfunc_re[i], temp_err_bar_data_re[i])

            #for imagine part
            temp_bar_cfunc_im = np.sum(self.cfunc_im,axis=0)/self.numf
            self.jack_cfunc_im = ( temp_bar_cfunc_im * self.numf - self.cfunc_im )/(self.numf-1)
            temp_err_bar_data_im = np.sqrt(self.numf-1)*np.std(self.jack_cfunc_im,axis=0)

            self.bar_cfunc_im = np.array([gv.gvar(404.0,404.0)]*self.size[3])
            for i in range(self.size[3]):
                self.bar_cfunc_im[i]= gv.gvar(temp_bar_cfunc_im[i], temp_err_bar_data_im[i])

            del temp_bar_cfunc_re,temp_err_bar_data_re,temp_bar_cfunc_im,temp_err_bar_data_im
        return 0
    #------------------------------------------------------------------------
    def bootstrop(self,mpi_comm,nb):
        import random
        self.resample_type = "Bootstrap"
        rank    = mpi_comm.Get_rank()
        mpisize = mpi_comm.Get_size()
        ##resample
        if rank == 0:
            numf = self.numf
            size = self.size
            cfunc_re = self.cfunc_re
            cfunc_im = self.cfunc_im
        else:
            numf = 0
            size =0
            cfunc_re = 0
            cfunc_im = 0
        numf     = mpi_comm.bcast(numf,    root=0)
        size     = mpi_comm.bcast(size,    root=0)
        cfunc_re = mpi_comm.bcast(cfunc_re,root=0)
        cfunc_im = mpi_comm.bcast(cfunc_im,root=0)

        random_arr = np.array([[0.0]*numf]*nb)
        for i in range(nb):
            for j in range(numf):
                random_arr[i,j] = random.randint(0,numf-1)
        # tem_btstrp = np.array([[0.0]*size[3]]*len(task))
        # print(np.array(random_arr))

        ##for real part
        if rank==0:
            self.btstrp_cfunc_re     = np.array([[0.]*self.size[3]]*nb)
            self.bar_btstrp_cfunc_re = np.array([gv.gvar(0.,0.)]*self.size[3])
        task = MPI_task_distribution(nb,mpisize,rank)
        tem_btstrp = np.array([[0.0]*size[3]]*len(task))
        for i in range(len(task)):
            for j in range(numf):
                tem_btstrp[i,:] = tem_btstrp[i,:] + cfunc_re[int(random_arr[task[i],j]), :]/numf
        if rank==0:
            self.btstrp_cfunc_re = tem_btstrp
            for process in range(1, mpisize):
                self.btstrp_cfunc_re = np.concatenate((self.btstrp_cfunc_re, mpi_comm.recv(source=process, tag=111)),axis=0)
            # print(self.btstrp_cfunc_re.shape)
        else:
            mpi_comm.send( tem_btstrp, dest=0, tag=111 )

        #for imaginary part
        if rank==0:
            self.btstrp_cfunc_im     = np.array([[0.]*self.size[3]]*nb)
            self.bar_btstrp_cfunc_im = np.array([gv.gvar(0.,0.)]*self.size[3])
        task = MPI_task_distribution(nb,mpisize,rank)
        tem_btstrp = np.array([[0.0]*size[3]]*len(task))
        for i in range(len(task)):
            for j in range(numf):
                tem_btstrp[i,:] = tem_btstrp[i,:] + cfunc_im[int(random_arr[task[i],j]), :]/numf
        if rank==0:
            self.btstrp_cfunc_im = tem_btstrp
            for process in range(1, mpisize):
                self.btstrp_cfunc_im = np.concatenate((self.btstrp_cfunc_im, mpi_comm.recv(source=process, tag=111)),axis=0)
            # print(self.btstrp_cfunc_im.shape)
        else:
            mpi_comm.send( tem_btstrp, dest=0, tag=111 )

        #average samples
        if rank==0:
            # for i in range(self.size[3]):
            self.bar_btstrp_cfunc_re = gv.gvar(
                np.mean(self.btstrp_cfunc_re,axis=0),
                np.sqrt(nb/(nb-1))*np.std(self.btstrp_cfunc_re,axis=0)
                                                    )
            self.bar_cfunc_re = self.bar_btstrp_cfunc_re
            # for i in range(self.size[3]):
            self.bar_btstrp_cfunc_im = gv.gvar(
                    np.mean(self.btstrp_cfunc_im,axis=0),
                    np.sqrt(nb/(nb-1))*np.std(self.btstrp_cfunc_im,axis=0)
                                                    )
            self.bar_cfunc_im = self.bar_btstrp_cfunc_im
        del cfunc_re,cfunc_im,random_arr,task,tem_btstrp
        return 0

    def ini_bstrp_2Darr(self,comm,arr_2D_re,arr_2D_im):
        self.numf = arr_2D_re.shape[0]
        rank    = comm.Get_rank()
        root = (rank==0)
        mpisize = comm.Get_size()
        if root:
            if(int(self.size[3]) != int(arr_2D_re.shape[1])):
                print("initail_with_arr:",f"time size {self.size[3]} don't equal to arr_2D_re {arr_2D_re.shape[1]}" )
                exit()
        self.btstrp_cfunc_re = arr_2D_re if root else 0
        self.btstrp_cfunc_im = arr_2D_im  if root else 0
        nb = self.btstrp_cfunc_re.shape[0] if root else 0
        self.bar_btstrp_cfunc_re = gv.gvar(
                np.mean(self.btstrp_cfunc_re,axis=0),
                np.sqrt(nb/(nb-1))*np.std(self.btstrp_cfunc_re,axis=0)
        )    if root else 0
        self.bar_cfunc_re = self.bar_btstrp_cfunc_re if root else 0
            # for i in range(self.size[3]):
        self.bar_btstrp_cfunc_im = gv.gvar(
                    np.mean(self.btstrp_cfunc_im,axis=0),
                    np.sqrt(nb/(nb-1))*np.std(self.btstrp_cfunc_im,axis=0)
        )    if root else 0
        self.bar_cfunc_im = self.bar_btstrp_cfunc_im  if root else 0

        return 0

    def eff_mass(self,tcut,type):
        comm,mpisize,rank = MPI_init(1)
        mpi_comm = comm
        from include.hadspec.include_meff import meff_arcch_sample_pall,meff_log_sample_pall
        if   type=='log':   self.meff = meff_log_sample_pall(mpi_comm, self,tcut)
        elif type=='arcch': self.meff = meff_arcch_sample_pall(mpi_comm, self,tcut)
        return 0

    def print_obj(self):
    # print all propeties.
        print(self.__dict__)
        return 0




#-------------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------
def read2pt(input_path,size,comdition,intrptr):
    import os
    import numpy as np
    from include.io.iog_reader import iog_read
    import re                       #find str between A and B
    numb_path = len(input_path)
    # intrptr  = ["z","gs","t"]
    V=(size[0]*size[1]*size[2])
    # V=1
    cfunc_re = np.zeros( (numb_path,size[3]) )    # Store correlation functions for different configurations, [i][j], i=configuration index, j=time
    cfunc_im = np.zeros( (numb_path,size[3]) )    # Store correlation functions for different configurations, [i][j], i=configuration index, j=time
    c=0
    print("file=",input_path)
    for file_same_list in input_path:
        arr1cfg_2pt_re = np.zeros((len(file_same_list),size[3]))
        arr1cfg_2pt_im = np.zeros((len(file_same_list),size[3]))
        i=0

        for f in file_same_list:
            print(f)
            iog = iog_read(f,intrptr)
            for icon in range(len(intrptr)-1):
                if (comdition[icon]!= "none"):
                    iog = iog.loc[(iog[intrptr[icon]] == comdition[icon])]
            iog_re   = iog['Re'].to_numpy()
            iog_im   = iog['Im'].to_numpy()
            timelen  = len(iog_re)
            res=r'_t(.*?)_m'
            if (timelen!=size[3]):
                print(f'>>>>>>>>>error:length of time {timelen} not equal to ensemble size {size[3]}!!!<<<<<<<<<<<<<')
                print(f)
                exit()
            try:
                tsr = int(re.findall(res,f)[0])
            except:
                tsr = 0
            arr1cfg_2pt_re[i,0:len(iog_re[tsr:])]  = iog_re[tsr:]/V
            arr1cfg_2pt_re[i,len(iog_re[tsr:]):]   = iog_re[:tsr]/V
            arr1cfg_2pt_im[i,0:len(iog_im[tsr:])]  = iog_im[tsr:]/V
            arr1cfg_2pt_im[i,len(iog_im[tsr:]):]   = iog_im[:tsr]/V
            i=i+1
        cfunc_re[c,:] = np.mean(arr1cfg_2pt_re, axis=0)
        cfunc_im[c,:] = np.mean(arr1cfg_2pt_im, axis=0)
        c=c+1
    return [cfunc_re ,cfunc_im]

def read2pt_simple(input_path,size,comdition,intrptr):
    import os
    import numpy as np
    from include.io.iog_reader import iog_read
    import re                       #find str between A and B
    numb_path = len(input_path)
    # intrptr  = ["z","gs","t"]
    V=(size[0]*size[1]*size[2])
    # V=1
    cfunc_re = np.zeros( (numb_path,size[3]) )    # Store correlation functions for different configurations, [i][j], i=configuration index, j=time
    cfunc_im = np.zeros( (numb_path,size[3]) )    # Store correlation functions for different configurations, [i][j], i=configuration index, j=time
    i=0
    for f in input_path:
        iog = iog_read(f,intrptr)
        print(iog)
        for icon in range(len(intrptr)-1):
            if (comdition[icon] != "none"):
                iog = iog.loc[(iog[intrptr[icon]] == comdition[icon])]
        iog_re   = iog['Re'].to_numpy()
        iog_im   = iog['Im'].to_numpy()
        timelen  = len(iog_re)
        cfunc_re[i,:] = iog_re/V
        cfunc_im[i,:] = iog_im/V
        i=i+1
    return [cfunc_re ,cfunc_im]


#-------------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------
def find_file(input_path,keys):
    import os
    ##"input_path" be a str of path
    ##"keys" is a str including key words like "beta6.20_mu-0.2770_ms-0.2400_L24x72 cfg29750 p0 ds100001515 m-0.2750 psk iog"
    arr_key=keys.split()
    files=os.listdir(input_path)
    folder = []
    i = 0
    for f in files:
        delta=1
        for k in arr_key:
            delta = delta*(k in f)
        if (delta==1):
            folder.append(f'{input_path}/{f}')
    if not folder:
        print(f">>>>>>>>find_file:err! I don't find {input_path} {keys},exit python3!<<<<<<<<<<")
        exit()
    # print(folder)
    return folder


def read2pt_cfg(comm,list_1D_filepath,size,comdition,intrptr):
    rank    = comm.Get_rank()
    mpisize = comm.Get_size()
    loc_task_list = MPI_task_distribution( len(list_1D_filepath),mpisize,rank)
    loc_1D_filepath = [list_1D_filepath[i] for i in loc_task_list]
    arr_2d_cfunc_re = np.array([[0.0]*size[3]]*len(loc_1D_filepath))
    arr_2d_cfunc_im = np.zeros_like(arr_2d_cfunc_re)

    [arr_2d_cfunc_re,arr_2d_cfunc_im] = read2pt_simple(
        loc_1D_filepath,size,comdition,intrptr
    )

    if rank == 0:
        for process in range(1, mpisize):
           if (loc_task_list.shape[0] != 0):
               arr_2d_cfunc_re = np.concatenate((arr_2d_cfunc_re,comm.recv(source=process, tag=0)),axis=0)
               arr_2d_cfunc_im = np.concatenate((arr_2d_cfunc_im,comm.recv(source=process, tag=1)),axis=0)
        return arr_2d_cfunc_re, arr_2d_cfunc_im

    else:
        comm.send( arr_2d_cfunc_re, dest=0, tag=0 )
        comm.send( arr_2d_cfunc_im, dest=0, tag=1 )
        return 0,0


def read2pt_cfg_tsrc(arr_1D_cfg,arr_2D_tsrc,list_2D_filepath,size,comdition,intrptr):
    if (len(arr_1D_cfg.shape) != 1):
        print("err:the dimension of arr_1D_cfg don't equal to 1")
        exit()
    if (len(arr_2D_tsrc.shape) != 2):
        print("err:the dimension of arr_2D_tsrc don't equal to 2")
        exit()
    if (arr_1D_cfg.shape[0] != arr_2D_tsrc.shape[0] ):
        print(f"err:the dimension of arr_1D_cfg {arr_1D_cfg.shape[0]} don't equal to arr_2D_tsrc {arr_2D_tsrc.shape[0]}")
        exit()

    arr_2d_cfunc_re = np.array([[0.0]*size[3]]*arr_1D_cfg.shape[0])
    arr_2d_cfunc_im = np.array([[0.0]*size[3]]*arr_1D_cfg.shape[0])

    [arr_2d_cfunc_re,arr_2d_cfunc_im] = read2pt(list_2D_filepath,size,comdition,intrptr)

    return arr_2d_cfunc_re, arr_2d_cfunc_im





#------------------------------------------------------
class Chipt_mq_data:
    def _ini_(self):
        self.m_pi      = 0
        self.m_quark   = 0
        self.f_pi      = 0
        self.zwp       = 0
        self.nb        = 0

        return 0

    def initail(self,data_m_pi,data_m_quark,data_f_pi,data_zwp):
        self.m_pi         = np.array(data_m_pi)
        self.m_quark      = np.array(data_m_quark)
        self.f_pi         = np.array(data_f_pi)
        self.zwp          = np.array(data_zwp)
        self.nb           = self.m_pi.shape[0]

        return 0


#------------------------------------------------------
class Tmdwf:
    def __init__(self,comm,*para,**k_para):
        "initial the objector Tmdwf"
        import include.clover.include_information_clover as info_clover

        self.rank = comm.Get_rank()
        self.root = (self.rank==0)
        ##### parameter#####
        inp_para = {}
        inp_para['No_ens']=int(0)
        inp_para['pmax']  =int(0)
        inp_para['pmax']  =int(0)
        inp_para['lmax']  =int(0)
        inp_para['bmax']  =int(0)
        inp_para['zmax']  =int(0)
        all_para = list(para)+list(k_para.values())
        if self.root:
            inp_para = general.pass_para(inp_para,all_para)
        inp_para = comm.bcast(inp_para,root=0)
        ##### parameter#####

        No_ens      =inp_para['No_ens']
        self.No_ens =inp_para['No_ens']
        self.pmax   = inp_para['pmax']
        self.lmax   = inp_para["lmax"]
        self.bmax   = inp_para["bmax"]
        self.zmax   = inp_para["zmax"]
        self.clover =info_clover.Information_clover()

        self.size = [
                self.clover.setup['nx'][No_ens], self.clover.setup['nx'][No_ens], self.clover.setup['nx'][No_ens],
                self.clover.setup['nt'][No_ens]
            ]
        comm.Barrier()
        return None

    def read_2darray(self,comm,*para,**k_para):
        "read iog file with 2-d filepath"
        from timeit import default_timer as timer
        ##### parameter#####
        inp_para = {}
        inp_para['file_path_2d'] = list([])
        all_para = list(para)+list(k_para.values())
        if self.root:
            inp_para = general.pass_para(inp_para,all_para)
        inp_para = comm.bcast(inp_para,root=0)
        ##### parameter#####
        file_path_2d = inp_para['file_path_2d']
        cfg_num = len(file_path_2d)
        self.cfg_num = cfg_num
        self.ori_data = numpy.ones((self.cfg_num,
                                    self.pmax+1,self.lmax+1,self.bmax+1,self.zmax+1,
                                    2,self.size[3],2)) if self.root else None
        file_path_2d = comm.bcast(file_path_2d,root=0)
        if not self.root:
            self.size = None
        self.size = comm.bcast(self.size,root=0)
        pmax = len(file_path_2d[0])
        for p in range(self.pmax):
            if self.root:
                t_start = timer()
            # comdi=["none",str(l),  str(b), str( z),     "none","none"]
            comdi=["none","none", "none" , "none", "none","none"]
            keys=[ 'cfg','l','b','z','opera',  't' ]
            re,im = self.read2pt_tmd(
                comm,
                list_1D_filepath=[ file_path_2d[i][p] for i in range(cfg_num)  ],
                size=self.size,
                comdition=comdi,
                intrptr=keys
            )
            if self.root:
                self.ori_data[:,p,:,:,:,:,:,0] = re
                self.ori_data[:,p,:,:,:,:,:,1] = im
                print(general.get_func_name(),":get the iog data with dimension",
                        re.shape,f";used {timer()-t_start} seconds.")
        return 0

    def read2pt_tmd(self,comm,list_1D_filepath,size,comdition,intrptr):
        def read2pt_simple_tmd(input_path,size,comdition,intrptr,dim):
            import os
            import numpy as np
            from include.io.iog_reader import iog_read
            import re                       #find str between A and B
            numb_path = len(input_path)
            # intrptr  = ["z","gs","t"]
            V=(size[0]*size[1]*size[2])
            # V=1
            # cfunc_re = np.zeros( (numb_path,size[3]) )    # Store correlation functions for different configurations, [i][j], i=configuration index, j=time
            cfunc_re = np.zeros( dim)    # Store correlation functions for different configurations, [i][j], i=configuration index, j=time
            cfunc_im = np.zeros( dim )    # Store correlation functions for different configurations, [i][j], i=configuration index, j=time
            i=0
            for f in input_path:
                iog = iog_read(f,intrptr)
                # print(iog)
                for icon in range(len(intrptr)-1):
                    if (comdition[icon] != "none"):
                        iog = iog.loc[(iog[intrptr[icon]] == comdition[icon])]
                # print(iog)
                # iog_re   = iog['Re'].to_numpy().reshape(11,11,11,2,72)
                iog_re   = iog['Re'].to_numpy().reshape(dim[1:])
                iog_im   = iog['Im'].to_numpy().reshape(dim[1:])
                cfunc_re[i,:] = iog_re/V
                cfunc_im[i,:] = iog_im/V
                i=i+1
            return [cfunc_re ,cfunc_im]


        rank    = comm.Get_rank()
        mpisize = comm.Get_size()
        loc_task_list = MPI_task_distribution( len(list_1D_filepath),mpisize,rank)
        loc_1D_filepath = [list_1D_filepath[i] for i in loc_task_list]

        dim = (len(loc_task_list), self.lmax+1,self.bmax+1,self.zmax+1,2,self.size[3])
        arr_2d_cfunc_re = np.zeros(dim)
        arr_2d_cfunc_im = np.zeros_like(arr_2d_cfunc_re)
        [arr_2d_cfunc_re,arr_2d_cfunc_im] = read2pt_simple_tmd(
            loc_1D_filepath,size,comdition,intrptr,dim
        )

        if rank == 0:
            for process in range(1, mpisize):
               if (loc_task_list.shape[0] != 'none'):
                   arr_2d_cfunc_re = np.concatenate((arr_2d_cfunc_re,comm.recv(source=process, tag=0)),axis=0)
                   arr_2d_cfunc_im = np.concatenate((arr_2d_cfunc_im,comm.recv(source=process, tag=1)),axis=0)
            return arr_2d_cfunc_re, arr_2d_cfunc_im

        else:
            comm.send( arr_2d_cfunc_re, dest=0, tag=0 )
            comm.send( arr_2d_cfunc_im, dest=0, tag=1 )
            return 0,0

    def get_wf(self,comm,*para,**k_para):
        ##### parameter#####
        inp_para = {}
        inp_para['p'] = int(0)
        inp_para['l'] = int(0)
        inp_para['b'] = int(0)
        inp_para['z'] = int(0)
        inp_para['opr'] = int(0)
        inp_para['num_bstrp'] = int(0)
        all_para = list(para)+list(k_para.values())
        if self.root:
            inp_para = general.pass_para(inp_para,all_para)
        inp_para = comm.bcast(inp_para,root=0)
        ##### parameter#####
        tpc = Correlator()
        if self.root:
            tpc.initail_with_2Darr(
                size=self.size,
                arr_2D_re=self.ori_data[:,
                    inp_para['p'],inp_para['l'],inp_para['b'],inp_para['z'],
                    inp_para['opr'],
                    :,0
                ],
                arr_2D_im=self.ori_data[:,
                    inp_para['p'],inp_para['l'],inp_para['b'],inp_para['z'],
                    inp_para['opr'],
                    :,1
                ]
            )
        import random
        random.seed(10)
        tpc.bootstrop(comm,nb=inp_para['num_bstrp'])

        return tpc



