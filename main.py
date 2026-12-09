import numpy
from layer import Layer
from net import Net
from random import randint
from numpy import array
import copy

def softmax(x):
    return x if x>0 else 0.001*x
td = array([
    [0,0],
    [0,1],
    [1,1],
    [1,0]
])
st = array([0,1,0,1])
step = 0.001

for j in range(20):
    n=Net([2,8,8,1], 2)
    for i in range(5000):
        n.batch_de(td, st, 4)

    print(n.batch_cal(td, 4))