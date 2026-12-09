import numpy



def _RELU(x):
    return numpy.maximum(x, 0)

def Dx_RELU(x):
    return 1 if x>0 else 0

def _W_MUL(w, a):
    #a:1xn w:mxn -> 1xm
    return a@w.T

def Dw_W_MUL(w, a):
    # -> nx1
    return a.T

def Di_W_MUL(w, a):
    return w

def _N_LOSS(y, x):
    return (x-y)**2

def Dx_N_LOSS(y, x):
    return 2*(x-y)

derivatives = {
    _RELU:Dx_RELU,
    _W_MUL:Dw_W_MUL,
    _N_LOSS:{'x':Dx_N_LOSS},
}

# Dx_N_LOSS(y,a1)*Dx_RELU(z)*Dw_W_MUL(w,a0)