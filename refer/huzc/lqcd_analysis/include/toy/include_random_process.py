import numpy as np
import gvar as gv
import random


a = np.random.normal(loc =0.0 , scale= 0,size = 4000)
print(np.mean(a),(4000/3999)*np.std(a))
b = np.linspace(-4,4,51)
c = np.zeros(50)
for i in a:
    if ( i>(-4) and i<4 ):
        num = int((i+4)/0.16)
        c[num] = c[num]+1
print(c)
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import style
plt.figure(figsize=(15, 10), dpi=140)
plt.plot(b[:-1],c)
print(
    f"plot -> ./Gaussian.png"
)
plt.savefig(f'./Gaussian.png')

