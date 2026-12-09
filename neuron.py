import numpy
 
class Neuron():
    def __init__(self, nconn:int, weights:numpy.ndarray, bias:float, activator) -> None:
        assert nconn == weights.shape[0]
        self.nconn = nconn
        self.weights = weights
        self.bias = bias
        self.activator = activator

    def calcu(self, inputs:numpy.ndarray)-> float:
        assert inputs.shape==self.weights.shape, 'invalid input'
        res = self.weights@inputs
        return self.activator(res+self.bias)
    

