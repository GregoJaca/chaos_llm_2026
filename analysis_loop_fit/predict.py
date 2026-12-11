"""Predictions for the stored final fits."""
import numpy as np


def H(t, tau, beta):
    t = np.maximum(np.asarray(t, float), 0)
    return t ** beta / (tau ** beta + t ** beta)


def powsat2(p, t):
    return p[0] * (1 - np.asarray(t, float) ** (-p[1]))


def hill1(p, t):
    t = np.asarray(t, float)
    return p[0] * (t - 1) ** p[2] / (p[1] ** p[2] + (t - 1) ** p[2])


def hill_creep(p, t):
    t = np.asarray(t, float)
    return p[0] * (t - 1) ** p[2] / (p[1] ** p[2] + (t - 1) ** p[2]) + p[3] * (t - 1)


def hill2(p, t):
    return p[0] * H(t, p[1], p[4]) + p[2] * H(t, p[3], p[4])


def hill2b(p, t):
    return p[0] * H(t, p[1], p[4]) + p[2] * H(t, p[3], p[5])


def hill2_fix20(p, t):
    return p[0] * H(t, p[1], 20.0) + p[2] * H(t, p[3], 20.0)


def rise_decay(p, t):
    t = np.asarray(t, float)
    return p[0] + p[1] * (1 - np.exp(-t / p[2])) * np.exp(-t / p[3])


def hill_fix1(p, t):
    t = np.asarray(t, float)
    return p[0] * (t - 1) / (p[1] + (t - 1))


def power1(p, t):
    t = np.asarray(t, float)
    return p[0] * (t - 1) ** p[1]


def exp0(p, t):
    return p[0] * (1 - np.exp(-np.asarray(t, float) / p[1]))


def log1(p, t):
    return p[0] * np.log1p((np.asarray(t, float) - 1) / p[1])


def pred(name, p, t):
    return {"powsat2": powsat2, "hill1": hill1, "hill_creep": hill_creep,
            "hill2": hill2, "hill2b": hill2b, "hill2_fix20": hill2_fix20,
            "rise_decay": rise_decay, "hill_fix1": hill_fix1,
            "power1": power1, "exp0": exp0, "log1": log1}[name](p, t)
