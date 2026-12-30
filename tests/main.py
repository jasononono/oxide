import sys, os

sys.path.append(os.getcwd())
from python import oxide as ox


a = ox.rand([3, 4])
b = ox.rand([3, 4])

print(a)
print(b)
print()

print(ox.ln(a))
print(ox.exp(a))
print(ox.maximum(a, b))
print(ox.minimum(a, b))
print(ox.step(a, b))