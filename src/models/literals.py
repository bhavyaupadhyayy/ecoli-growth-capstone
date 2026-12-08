from typing import Literal

Connector = Literal[
    "dot",              # equivalent to cos
    "one_minus_sin",    # 1 - sin
    "cos_squared",      # cos^2
    "linear",           # linear combination of mixed traits (a*g1*e1 + b*g2*e2)
]
LossType = Literal[
    "mse", # mean squared error: (pred-true)^2
    "mape", # mean absolute percent error: |pred-true|/true
]