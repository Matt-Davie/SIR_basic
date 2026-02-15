import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt

# 1. Define the ODE function
def sir_model_equations(y, t, N, beta, gamma):
    S, I, R = y
    dSdt = -beta * S * I / N
    dIdt = beta * S * I / N - gamma * I
    dRdt = gamma * I
    return dSdt, dIdt, dRdt

# 2. Set initial conditions and parameters
N = 1000  # Total population
I0 = 1    # Initial number of infected individuals
R0 = 0    # Initial number of recovered individuals
S0 = N - I0 - R0 # Initial number of susceptible individuals
y0 = S0, I0, R0 # Initial conditions vector

beta = 0.2  # Infection rate
gamma = 1./10 # Recovery rate (1/gamma is the recovery period in days)

# 3. Define time points (days)
t = np.linspace(0, 100, 1000) # Grid of time points (100 days, 1000 samples)

# 4. Solve the differential equations
# 'args' passes the parameters N, beta, gamma to the sir_model_equations function
solution = odeint(sir_model_equations, y0, t, args=(N, beta, gamma))
S, I, R = solution.T # Transpose the solution to get separate S, I, R arrays

# 5. Plot the results
plt.figure(figsize=(10, 6))
plt.plot(t, S, 'b-', label='Susceptible')
plt.plot(t, I, 'r-', label='Infected')
plt.plot(t, R, 'g-', label='Recovered')
plt.xlabel('Time (days)')
plt.ylabel('Number of individuals')
plt.title('SIR Model Simulation')
plt.legend()
plt.grid(True)
plt.show()
