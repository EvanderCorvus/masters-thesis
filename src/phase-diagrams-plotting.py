import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['mathtext.fontset'] = 'cm'
# plt.rcParams['font.family'] = 'CMU Sans Serif'
plt.rcParams['font.size'] = 18
vision_range = [5, 10, 15, 20]
n_agents = [16, 32, 64]

compact = np.array([[5, 16], [5, 32,], [5, 64], [10, 16]])
mixed = np.array([[10, 32], [15, 16], [15, 32], [7.5, 16], [7.5, 32], [7.5, 64], [12.5, 16], [12.5, 32], [17.5, 16]])
dispersed = np.array([[10, 64], [15, 64], [20, 16], [20, 32], [20, 64], [12.5, 64], [17.5, 32], [17.5, 64]])

plt.figure(figsize=(8, 6))

plt.scatter(compact[:, 0], compact[:, 1], c='blue', marker = 'v', label='Compact', s=200)
plt.scatter(mixed[:,0], mixed[:, 1], c='red', marker = 's', label='Mixed', s=200)
plt.scatter(dispersed[:, 0], dispersed[:, 1], c='black', marker = 'd', label='Dispersed', s=200)
# plt.yscale('log')
# plt.yticks([10, 20, 30, 40, 50, 60, 70])  # Adjust based on your data range
# #plt.yticklabels(['10', '20', '30', '40', '50', '60', '70'])

plt.xlabel('Vision Radius in '+r'$\sigma$')
plt.ylabel('Number of Agents')
plt.legend()

plt.savefig('phase-diagram.png')