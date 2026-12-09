from __future__ import annotations
import numpy
import random

class Layer:
    def __init__(self, inp:int, neuron:int=0, actfunc=lambda x:numpy.maximum(x, 0) , weights:numpy.ndarray|None=None, bias:numpy.ndarray|None=None) -> None:
    #     self.size = (neuron, inp)
    #     self.weights = weights if weights else numpy.ones(self.size)
    #     self.bias = bias if bias else numpy.zeros(self.size[0])
    #     self.actfunc = actfunc
    # def cal(self, inputs:numpy.ndarray):
    #     assert self.weights is not None and self.bias is not None, 'Layer hasn\'t intialized'
    #     assert self.weights.T.shape[0]==inputs.shape[0], 'invalid inputs'
    #     return self.actfunc(self.weights@inputs+self.bias)
        self.W = weights if weights else numpy.zeros((inp, neuron))
        for i in range(inp):
            for j in range(neuron):
                self.W[i, j]+=random.uniform(-0.5, 0.5)
            
        self.B = bias if bias else numpy.ones((neuron))
        self.actfunc = actfunc
    
