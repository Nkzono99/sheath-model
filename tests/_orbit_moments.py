"""Probe the native moments at arbitrary energies for independent velocity integrals."""

import ctypes as ct

import numpy as np

from sheath_model._native import bind, vec, vector


def _density(psi, barrier, drift, separable):
    psi = np.asarray(psi, dtype=float)
    values = vector(psi.ravel())
    free, reflected = np.empty_like(values), np.empty_like(values)
    call = bind("sm_orbit_density", ct.c_bool, ct.c_int, vec, ct.c_double, ct.c_double, vec, vec)
    call(separable, values.size, values, barrier, drift, free, reflected)
    return free.reshape(psi.shape)[()], reflected.reshape(psi.shape)[()]


def electron_density(psi, barrier, drift):
    return _density(psi, barrier, drift, False)


def separable_electron_density(psi, barrier, drift):
    return _density(psi, barrier, drift, True)
