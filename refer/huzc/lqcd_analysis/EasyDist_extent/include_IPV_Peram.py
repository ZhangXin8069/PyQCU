import os
import sys
script_path = os.path.dirname(os.path.abspath(__file__))
text_file_path = os.path.join(script_path, "path_ED.txt")
easy_dist=open(text_file_path,'r').readline().strip('\n')
# easy_dist = "/public/home/huzhch_p/application/EasyDistillation/"
sys.path.append(easy_dist) 

lqcd_analysis = "../"
sys.path.append(lqcd_analysis) 
import include
from include import MPI_init,MPI_gather_np
from include import distillation as dist
from .include_perambulator import Peram_v2






# class IPV_Peram(Peram_v2):



