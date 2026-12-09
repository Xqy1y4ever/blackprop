import numpy

class Cache:
    def __init__(self, A, Z) -> None:
        self.A = A # X_n = A_n-1
        self.Z = Z

class Des:
    def __init__(self, dW, dB) -> None:
        self.dW = dW
        self.dB = dB

    def __add__(self, other):
        return Des(self.dW+other.dW, self.dB+other.dB)

    def __mul__(self, other):
        return Des(self.dW*other, self.dB*other)

    def __truediv__(self, other):
        return Des(self.dW/other, self.dB/other)