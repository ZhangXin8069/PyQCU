import numpy as np,numpy
import gvar
import lsqfit

def polynomial_fit(x, y,n):
    # def the function
    def func_poly(x,p0):
        n = len(list(p0.keys()))
        p_arr = numpy.array(([gvar.gvar("0.0(0.0)") for i in range(n)]))
        for i in range(n):
            s = f'a{i}'
            p_arr[i] = p0[s]

        return sum(p_arr[i] * x**i for i in range(n))

    p_guess = {}
    for i in range(n):
        srs = f"a{i}"
        p_guess.update({srs:1.0})
    # p_guess = {'a0':1,'a1':1,"a2":1}

    fit = lsqfit.nonlinear_fit(data=(x, y), fcn=func_poly, p0=p_guess,debug=True,svdcut=1e-8 )
    # print(fit.format(True))

    return fit


# x = np.array([0, 1, 2, 3, 4, 5])
# y = gvar.gvar(["0.1(0.01)","0.9(0.1)" , "2.2(0.2)","2.8(0.3)" , "3.8(0.3)", "5.1(0.6)"])

# n = 4
# fit = polynomial_fit(x, y, n)
# print(fit.format(True))

