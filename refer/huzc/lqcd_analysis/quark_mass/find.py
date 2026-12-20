# sourcery skip: avoid-builtin-shadow
import os
from timeit import default_timer as timer
input="/root/LQCD_analysis/quark_mass_joint_fit/input/hubl_date/beta6.20_mu-0.2770_ms-0.2400_L24x72/Twopt/"
str="beta6.20_mu-0.2770_ms-0.2400_L24x72 cfg29750 p0 ds100001515 m-0.2750 psk iog"
key=str.split()
print(key)
t0 = timer()
filename=os.listdir(input)
folder=[]
for file in filename:
    delta=1
    for i in key:
        delta=delta*(i in file) 
    if (delta==1):
        folder.append(file)
tf = timer()
print(tf-t0)
print(folder)
