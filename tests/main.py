import sys, os

sys.path.append(os.getcwd())
from python import oxide as ox


A = ox.zeros([7, 4], ox.float32)
B = ox.rand([7, 4])

A[:] = B # alternative syntax

print(A)