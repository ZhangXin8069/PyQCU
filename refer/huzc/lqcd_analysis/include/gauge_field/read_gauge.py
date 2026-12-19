import sys
import os
# sys.path.append("/public/home/huzhch/applications/PyLatticeIO/pylatticeio")

script_path = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_path+"/PyLatticeIO/")
import pylatticeio
from pylatticeio import readChromaQIOGauge as readQIOGauge
# chroma import readQIOGauge



def readGaugeLime(path):
    return readQIOGauge(path)    #(Nd, Lt, Lz, Ly, Lx, Nc, Nc)  Nd 0123->xyzt



def main():

    # gauge = readQIOGauge("/public/home/huzhch/data/public_cfg/beta6.20_mu-0.2770_ms-0.2400_L24x72/beta6.20_mu-0.2770_ms-0.2400_L24x72_cfg_10000.lime")
    gauge = readGaugeLime("/public/home/huzhch/data/public_cfg/beta6.20_mu-0.2770_ms-0.2400_L24x72/beta6.20_mu-0.2770_ms-0.2400_L24x72_cfg_10000.lime")
    # print(gauge)
    print(gauge.shape)   #(Nd, Lt, Lz, Ly, Lx, Nc, Nc)  Nd 0123->xyzt



if __name__=='__main__':
    main()





