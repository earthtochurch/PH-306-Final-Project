"""Test the NBA basketball physics engine."""

import numpy as np

from physics import equations

# Initial basketball state
initial_state = np.array([
    0.0,   # x position (m)
    0.0,   # y position (m)
    2.0,   # z position (m)
    3.0,   # x velocity (m/s)
    6.0,   # y velocity (m/s)
    7.0,   # z velocity (m/s)
])

# Calculate the derivatives at t = 0 seconds
derivatives = equations(0.0, initial_state)

print("Initial state:")
print(initial_state)

print("\nState derivatives:")
print(derivatives)
