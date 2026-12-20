import numpy as np,numpy
import gvar as gv
import inspect
from include.MPI.include_MPI_tool import MPI_task_distribution
import include.include_general as general




def jackknife(data,dim=0):
    num  = data.shape[dim]
    bar  = np.mean(data,axis=dim)
    jack = ( bar * num - data )/(num-1)
    # temp_err_bar_data_re = np.sqrt(self.numf-1)*np.std(jack_cfunc_re)  
    return jack



def bootstrop(data,dim,nB,seed):

    print(data.shape)

    def get_slice(array, dim, a):
        "this function be used to get a slice of numpy array"
        # print('huzhch:',array)
        slices = [slice(None)] * array.ndim
        slices[dim] = a
        sliced_array = array[tuple(slices)]
        return sliced_array

    import random

    numf       = data.shape[dim]
    random.seed(seed)
    random_arr = np.array([[0.0]*numf]*nB)
    for i in range(nB):
        for j in range(numf):
            random_arr[i,j] = random.randint(0,numf-1)
    print(random_arr[0])
    # print("random number:",random_arr[3,9])
        
    tem_btstrp = np.zeros( ((nB,)+ get_slice(data,dim,0).shape ),dtype=complex)
    
    for i in range(nB):
        for j in range(numf):
            tem_btstrp[i,:] = tem_btstrp[i,:] + get_slice(data,dim,int( random_arr[i,j]))/numf
    return tem_btstrp


