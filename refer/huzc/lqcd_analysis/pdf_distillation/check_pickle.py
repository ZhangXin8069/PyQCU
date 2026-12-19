import numpy
import pickle


data = pickle.load(open(".//./output//1.C24P29/Nuc_3pt/9900/Two_Nuc_3pt_cfg9900_m-0.2770_P000000.pickle",'rb'))
    #     print(general.get_func_name(),":check peram_curt_all",peram_curt)
data =data.reshape(72,25,11)
print(data.reshape)
for i in range(data.shape[0]):
    print(i,data[i])
