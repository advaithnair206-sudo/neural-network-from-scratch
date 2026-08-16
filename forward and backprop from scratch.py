import numpy as np
import random
m = random.random()   
b = random.random()
a=0.01
def func(x):
    return x*m +b
def sigmoid(x):
    return 1 / (1 + np.exp(-x))
def relu(x):
    return np.maximum(0, x) 
def tanh(x):
    return np.tanh(x)
x = np.array([-2, -1, 0, 1, 2])
Y = np.array([0, 0, 1, 1, 1])
m1 = random.random()
b1 = random.random()
m2 = random.random()
b2 = random.random()
m3 = random.random()
b3 = random.random()
print("current values of m and b:", m1, b1, m2, b2, m3, b3)
for _ in range(1000):
    Z1 = m1*x + b1
    A1 = np.tanh(Z1)
    Z2 = m2*A1 + b2
    A2 = relu(Z2)
    Z3 = m3*A2 + b3
    A3 = sigmoid(Z3)
    cost = -np.mean(
    Y*np.log(A3 + 1e-8)
    + (1-Y)*np.log(1-A3 + 1e-8))
    print(cost)
    dz3 = A3 - Y
    dw3=0.2*dz3*A2
    db3=0.2*np.sum(dz3)
    da2=m3*dz3
    dz2=da2*(Z2>0)
    dw2=0.2*dz2*A1
    db2=0.2*np.sum(dz2)
    da1=dz2*m2
    dz1=da1*(1-A1**2)
    dw1=0.2*dz1*x
    db1=0.2*np.sum(dz1)
    m3 = m3 - a*np.sum(dw3)
    b3 = b3 - a*db3
    m2 = m2 - a*np.sum(dw2)
    b2 = b2 - a*db2
    m1 = m1 - a*np.sum(dw1)
    b1 = b1 - a*db1
print("updated values of m and b:", m1, b1, m2, b2, m3, b3)



