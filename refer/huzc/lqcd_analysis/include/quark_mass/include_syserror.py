import numpy
import gvar


def sys_err(data1,data2):

    dif   = abs(data1.mean -data2.mean)
    delta = abs(data1.sdev**2 - data2.sdev**2)**0.5
    if dif<=delta:
        sys_err_val = 0.0
    else:
        sys_err_val = abs(dif**2 - delta**2)**0.5 
    return sys_err_val


if __name__ == '__main__':
    data1 = gvar.gvar(  "4.74(11)"   )
    data2 = gvar.gvar(  "4.65(08)"   )
    print(data1,sys_err(data1,data2))
