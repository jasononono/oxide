import sys, os

sys.path.append(os.getcwd())
from python import oxide as ox


a = ox.rand([2, 10])
print(a)
a[1] = 4
print(a)