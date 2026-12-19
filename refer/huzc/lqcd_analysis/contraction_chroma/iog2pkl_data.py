import include.include_general as general
import numpy
import os
import pickle
import gvar
from mpi4py import MPI



def main():


    # warnings.filterwarnings("ignore")
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    mpisize = comm.Get_size()

    cfg_list_path = "/public/home/huzc/Applications/lqcd_analysis/contraction_chroma/list_folder/list_beta6.20_mu-0.2770_ms-0.2400_L24x72" 
    # cfg_list = [line.strip("\n") for line in open(f"{xml_info.dir['list_folder']}/list_{cfg_name}","r")]
    cfg_list = [line.strip("\n") for line in open(cfg_list_path,"r")]
    mq_list  = ["-0.2770"]
    cfg_num  = len(cfg_list)
    # print(cfg_list)

    mom_list = [0, 1 ,2 ,3 , 4] 
    t_src_arr = numpy.array([[0] for i in range(cfg_num)])
    # print(t_src_arr)
    ds = 100001515
    cfg_size = [24,24,24,72]
    tcut = [30,30,20,15,10]
    
    input_link = "/public/home/huzc/Applications/lqcd_analysis/contraction_chroma/output/1.C24P29/"  
    output_link = "./output/1.C24P29_pydata/"
    cfg_name = "beta6.20_mu-0.2770_ms-0.2400_L24x72"

    def func_path(cfg_name,cfg,mom,ds,tsrc,mq):
        path = f"{input_link}/{cfg}/Twopt_{cfg_name}_cfg{cfg}_P{mom}_ds{ds}_tsrc{tsrc}_m{mq}_psk.iog"
        if (str(os.path.exists(f"{path}"))=="False"):
            print(f"{path} doesn't exsit")
            raise ValueError
        return path


    def core_read_iog():
        import include.include_object
        comdi = ["none","none","none","none","none","none"] 
        arr_path = [[func_path(cfg_name,cfg_list[c],mom,ds,t,mq) for t in t_src_arr[c,:]] for c in range(len(cfg_list))]
        re,im = include.include_object.read2pt_cfg_tsrc(
            arr_1D_cfg=numpy.array(cfg_list), arr_2D_tsrc=t_src_arr,list_2D_filepath=arr_path,
            size=cfg_size,comdition=comdi,intrptr=["conf","t2","xx","channel","ds","mom"]
        )
        tpc=include.include_object.Correlator()
        tpc.initail_with_2Darr(size=cfg_size,arr_2D_re=re,arr_2D_im=im)

        tpc.ave_fwd_bcwd(comm,symmetry=0)
        tpc.resample_type = "Jackknife"
        tpc.jackknife(comm)

        print("Correlator:\n",tpc.bar_cfunc_re)
        tpc.eff_mass(comm,tcut_2,'arcch')
        print("effective mass:\n",tpc.meff.eff_mass)
        return tpc

    im = -1
    for mom in mom_list:
        im = im +1 
        for mq in mq_list:
            tcut_2 = tcut[im]
            tpc = core_read_iog()
            path_save = f"{output_link}/Twopt_{cfg_name}_P{mom}_ds{ds}_m{mq}_psk.pkl"
            pickle.dump(tpc,open(path_save,"wb"))
            print(f"save data to [{path_save}]")

    # def core_plot_2pt():


if __name__=="__main__":
    main()
