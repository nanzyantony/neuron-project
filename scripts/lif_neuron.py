"""
Simple Leaky Integrate-and-Fire (LIF) neuron model
Author: Nancy Antony
"""

import numpy as np
import matplotlib.pyplot as plt

# Simulation parameters
dt = 0.1          # time step (ms)
T = 100           # total time (ms)
time = np.arange(0, T, dt)

# Neuron parameters
V_rest = -65.0    # resting potential (mV)
V_th = -50.0      # threshold potential (mV)
V_reset = -70.0   # reset potential (mV)
tau = 10.0        # membrane time constant (ms)
I = 1.5           # input current

# Initialize membrane voltage
V = np.zeros(len(time))
V[0] = V_rest

# LIF neuron simulation
for t in range(1, len(time)):
    V[t] = V[t-1] + dt * (-(V[t-1] - V_rest) / tau + I)
    if V[t] >= V_th:
        V[t] = V_reset

# Plot result
plt.plot(time, V)
plt.xlabel("Time (ms)")
plt.ylabel("Membrane Voltage (mV)")
plt.title("Leaky Integrate-and-Fire Neuron")
plt.show()
