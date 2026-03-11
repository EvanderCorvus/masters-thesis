import numpy as np
import matplotlib.pyplot as plt
import cmasher as cmr
from tqdm import tqdm
import os

import dotenv
import shutil
from numba import njit
from tqdm import tqdm
import seaborn as sns
import argparse
from scipy.spatial.distance import jensenshannon
#from umap import UMAP
import json
import pandas as pd
import ast
import h5py



@njit
def dist_PBC(states, size, origin):
    dx = np.abs(origin - states)
    dx = np.where(dx > size / 2, size - dx, dx)
    dist = np.sqrt((dx ** 2).sum(axis=-1))
    return dist

@njit
def relative_vectors_pbs(states, size, origin):
    N, D = states.shape
    relative_vectors = np.empty((N, D), dtype=np.float64)
    for i in range(N):
        #if not mask[sorting_indices[i]]: break
        delta = states[i] - origin
        relative_vectors[i] = delta - np.round(delta / size) * size
    return relative_vectors

@njit
def center_of_mass_PBC(states, size):
    thetas = 2*np.pi*states/size
    center_of_mass = np.empty(states.shape[1], dtype=np.float64)
    for i in range(states.shape[1]):
        xi = np.cos(thetas[:, i]).mean()
        zeta = np.sin(thetas[:, i]).mean()
        phi = np.arctan2(-zeta, -xi) + np.pi
        center_of_mass[i] = size*phi/(2*np.pi)
    return center_of_mass

@njit
def analytic_eigen_2x2(a, b, d, flip_sign=False):
    t = (a + d) * 0.5
    s = np.sqrt(((a - d) * 0.5)**2 + b**2)
    lambda1 = t + s   # larger
    lambda2 = t - s   # smaller
    if np.abs(b) < 1e-12:
        # diagonal (or nearly) — choose canonical basis
        if a >= d:
            v1 = np.array([1.0, 0.0], dtype=np.float64)
            # v2 = np.array([0.0, 1.0], dtype=np.float64)
        else:
            v1 = np.array([0.0, 1.0], dtype=np.float64)
            # v2 = np.array([1.0, 0.0], dtype=np.float64)
    else:
        v1 = np.array([b, lambda1 - a], dtype=np.float64)
        v1 /= np.linalg.norm(v1)
        # v2 = np.array([b, lambda2 - a], dtype=np.float64)
        # v2 /= np.linalg.norm(v2)
    if flip_sign and v1[0] < 0:
        v1[0] *= -1
        v1[1] *= -1

    return lambda1, lambda2, v1

@njit
def eigen_calculation(states, size, flip_sign=False):
    
    origin = center_of_mass_PBC(states, size)
    relative_vectors = relative_vectors_pbs(states, size, origin)
    n_agents = states.shape[0]
    local_moment_of_inertia = np.zeros((2, 2), dtype=np.float64)
    for j in range(n_agents):
        relative_pos = relative_vectors[j]
        r2 = np.linalg.norm(relative_pos)**2

        local_moment_of_inertia[0][0] += r2 - (relative_pos[0] * relative_pos[0])
        local_moment_of_inertia[1][1] += r2 - (relative_pos[1] * relative_pos[1])
        local_moment_of_inertia[0][1] += -(relative_pos[0] * relative_pos[1])
    
    local_moment_of_inertia[1][0] = local_moment_of_inertia[0][1]
    # eigenvalues, eigenvectors = np.linalg.eigh(local_moment_of_inertia)
    
    # eigenvec = eigenvectors[np.argmax(eigenvalues)]
    # if eigenvec[0] < 0: eigenvec*= -1

    lambda1, lambda2, v1 = analytic_eigen_2x2(
        local_moment_of_inertia[0][0],
        local_moment_of_inertia[0][1],
        local_moment_of_inertia[1][1],
        flip_sign=flip_sign
    )

    return lambda1, lambda2, v1


@njit
def pair_distances(states, size):
    t, N, _ = states.shape
    distances = np.empty((t, N*(N - 1)//2))
    for k in range(t):
        idx = 0
        dist = np.empty((N*(N-1)//2), dtype=np.float64)
        for j in range(N):
            for i in range(j+1, N):
                d = dist_PBC(states[k, j], size, states[k, i])
                dist[idx] = d
                idx += 1
        distances[k] = dist

    return distances.flatten()

