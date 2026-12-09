import numpy
import copy
import cache

from layer import Layer

class Net:
    """govern the layers of which it consists and the datas that flowing through it"""
    def __init__(self, layers:list[int], inp, lossfunc=None) -> None:
        # self.first = first
        # self.last = last
        # self.hidden = hidden
        # self.datas=[]
        # self.scale = len(self.hidden)
        # self.step = -1
        # self.pre = (None,None)
        # self.lossfunc = lossfunc if lossfunc else func._N_LOSS
        # self.maxn = maxn if maxn else 0
        self.layers:list[Layer] = []
        for i in range(len(layers)):
            self.layers.append(Layer(layers[i-1], layers[i]) if i>0 else Layer(inp, layers[i])) #[2,2,1],2
        self.cache:list[cache.Cache] = []
        self.bcache:list[numpy.ndarray] = []
        self.des: list[cache.Des] = []
        self.step=0
        self.layern = len(self.layers)


    def forward_step(self):
        Z=self.cache[-1].A@self.layers[self.step].W + self.layers[self.step].B
        A=self.layers[self.step].actfunc(Z)
        self.cache.append(cache.Cache(A, Z))
        self.step+=1

    def cal(self, input):
        self.cache.append(cache.Cache(input, input))
        for i in range(len(self.layers)):
            self.forward_step()
        return self.cache[-1].A
    
    def loss(self, input, output):
        self.cache.append(cache.Cache(input, input))
        for i in range(len(self.layers)):
            self.forward_step()
        return (self.cache[-1].A-output)**2
    
    def backward_prop(self, outputb):
        dLdy = 2*(self.cache[self.step].A-outputb)
        dydz = 1*(self.cache[self.step].Z>0)
        dLdz = dLdy*dydz #1x1
        dzdA = self.layers[-1].W.T #2x1.T
        dLdA = dLdz@dzdA
        dzdW = self.cache[self.step-1].A.T #2x1
        dLdW = numpy.outer(dzdW, dLdz)
        dLdB = dLdz
        self.des.append(cache.Des(dLdW, dLdB))
        self.bcache.append(dLdA)
        self.step-=1
        while self.step>=1:
            self.back_step()
        

        # assert self.step==len(self.layers)
        # # self.bcache[len(self.layers)-self.step]
        # dLdA = 2*(self.cache[self.step].A.T-outputb)
        # dAdZ = numpy.ones(self.layers[-1].W.shape[0])@(1*(self.cache[self.step].Z>0))
        # dZdW = (numpy.ones(self.layers[-1].W.shape[1])@self.cache[self.step-1].A).T
        # dZdAf = self.layers[self.step-1].W.T
        # self.bcache.append(cache.BCache(dAdZ, dZdW, dZdAf, dLdA))
        # while self.step>=1:
        #     self.back_step()
        # # r = numpy.zeros((len(self.layers), self.layers[0].W.shape[0], self.layers[0].W.shape[1]))
        # # return r

    def back_step(self):
        dLdA = self.bcache[self.layern-self.step-1]
        dAdz = 1*(self.cache[self.step].Z>0)
        dzdAf = self.layers[self.step-1].W.T
        dLdz = dLdA*dAdz
        dLdB = dLdz
        dLdAf = (dLdz)@dzdAf
        self.bcache.append(dLdAf)
        dzdW = self.cache[self.step-1].A.T #2x1
        dLdW = numpy.outer(dzdW, dLdz)
        self.des.append(cache.Des(dLdW, dLdB))
        self.step-=1
        # dAdZ = 1*(self.cache[self.step-1].Z>0)
        # dZdW = self.cache[self.step-1].A.T
        # #dZdW@dAdZ.T
        # dZdAf = self.layers[self.step-1].W.T
        # # dZdAf.T@dAfdW
        
        # self.step -=1
        # self.bcache.append(cache.BCache(dAdZ, dZdW, dZdAf))

    def take_de(self, layern):
        return self.des[self.layern-layern-1]
    
        # rr = numpy.zeros((self.scale+2, self.first.size[0], self.first.size[1]))
        # for i in range(batch_size):
        #     input = inputb[i]
        #     output = outputb[i]
        #     res = self.forward_prop(input)
        #     dl = func.derivatives[self.lossfunc](output, res)
        #     dw = []
        #     daf = []
        #     r=numpy.zeros((self.scale+2, self.first.size[0], self.first.size[1]))
        #     dw.append(func.Dw_W_MUL(self.last.weights, self.datas[-1]))
        #     daf.append(func.Dx_RELU(self.datas[-1]@self.last.weights.T))
        #     r+=(dl*daf[-1]*dw[-1])
        #     #@?
        #     for i in range(self.scale-2, -1, -1):
        #         dw.append(func.Dw_W_MUL(self.hidden[i].weights, self.datas[i]))
        #         daf.append(func.Dx_RELU(self.datas[i]@self.hidden[i].weights.T))
        #         r+=(r[-1]*daf[-1]@dw[-1])    
        #     rr+=r
        # return rr
        #dl*daf[-1]*dw[-1]*...

        """
        layer_n:[n1:[w11, w12],
                 n2:[w21, w22]]
        bias?x
        a0=w0*inp(2x1)
        ->z1 = relu(a0)[2x1]
        a1 = w1*z1
        ->z2
        res = w2[1x2]*z2[2x1]
        loss = res-y(1*1)
        dl/w2_11 dl/w2_12:
        dl/dres<(2(res-y))>*dres/dw2_nn<z2>
        
        dres = w2_11*z2_11+w2_12*z2_21
        dZ<1xm?>
        dw<nx1>
        dw(a.T)@dZ
        -> z2_11 z2_21

        dl/w2_nn
        ->dl/dw1
        dl/dres * dres/dz2 <w2>[1x2] * dz2/da1<daf[-1]> @ da1/dw1<z1>[2x1]

        l1  l2  l3
    inp->a1->z1->a2->z2
        w0  act w1     
        
        """

    # def backward_step(self, dw, dz):
    #     # if self.step==self.scale:
    #     #     dL = func.derivatives[self.lossfunc]['x'](self.)
    #     daf = numpy.zeros((self.step, self.hidden[self.step].size[0], self.hidden[self.step].size[1]))
    #     r = numpy.zeros((self.scale+2, self.max_n))
    #     for i in range(self.scale-2, -1, -1):
    #         dw.append(func.Dw_W_MUL(self.hidden[i].weights, self.datas[i]))
    #         daf+=func.Dx_RELU(self.datas[i]@self.hidden[i].weights.T)
    #         r+=(r[-1]*daf[-1]@dw[-1]) 
    #     dw_i = func.derivatives
            

    # def temp_modify(self, layern, delta):
    #     assert layern>=-1 and layern<=self.scale, 'layern out of range'
    #     if layern==-1:
    #         self.pre = (layern, copy.deepcopy(self.first))
    #     elif layern==self.scale:
    #         self.pre = (layern, copy.deepcopy(self.scale))
    #     else:
    #         self.pre = (layern, copy.deepcopy(self.hidden[layern]))
    #     self.modify(layern, delta)
        
    def modify(self, layern, step, delta:cache.Des):
        layer = self.layers[layern]
        layer.W = layer.W-step*delta.dW
        layer.B -= step*delta.dB

    def descent(self, deltas:list[cache.Des]):
        for i in range(len(deltas)):
            self.modify(i, 0.01, deltas[len(deltas)-i-1])

    def batch_de(self, input, output, batch_size):
        batch_loss = 0
        batch_de = []
        for i in range(batch_size):
            batch_loss+=self.loss(input[i], output[i])
            self.backward_prop(output[i])

            batch_de = self.des if i==0 else [batch_de[j]+self.des[j] for j in range(len(batch_de))]
            self.step=0
            self.des=[]
            self.cache=[]
            self.bcache=[]
        batch_loss/=batch_size
        batch_de = [i/batch_size for i in batch_de]
        self.descent(batch_de)

    def batch_cal(self, input, batch_size):
        res = []
        for i in range(batch_size):
            res.append(self.cal(input[i]))
            self.step=0
            self.cache=[]
        return res