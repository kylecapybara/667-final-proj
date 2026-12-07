#!/usr/bin/env python3
"""Gauss linking numbers between chain pairs in the final extensional structures.

Segment-pair formula (Klenin & Langowski style): for segments A=[a1,a2] and
B=[b1,b2], with P1=a1-b1, P2=a2-b1, P3=a2-b2, P4=a1-b2, the Gauss-integral
contribution is Omega(P1,P2,P3)+Omega(P1,P3,P4), where Omega is the signed
solid angle of the triangle with vertices at the origin (Van Oosterom-Strackee).
Linking number = sum over segment pairs / (4 pi).

Chains are open; the pair sum is a real number. Periodicity: chain j is shifted
by one lattice vector so its centre of mass is nearest chain i (one image only).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_topology as at  # noqa: E402


def tri_solid_angle(u, v, w):
    """Signed solid angle of the triangle (origin,u,v,w); arrays (...,3)."""
    nu = np.linalg.norm(u, axis=-1)
    nv = np.linalg.norm(v, axis=-1)
    nw = np.linalg.norm(w, axis=-1)
    num = np.einsum("...i,...i", u, np.cross(v, w))
    den = (nu * nv * nw + np.einsum("...i,...i", u, v) * nw
           + np.einsum("...i,...i", u, w) * nv + np.einsum("...i,...i", v, w) * nu)
    return 2.0 * np.arctan2(num, den)


def gauss_linking(A, B):
    """Gauss linking sum for open polylines A (n,3) and B (m,3)."""
    a1, a2 = A[:-1][:, None, :], A[1:][:, None, :]
    b1, b2 = B[:-1][None, :, :], B[1:][None, :, :]
    P1 = a1 - b1
    P2 = a2 - b1
    P3 = a2 - b2
    P4 = a1 - b2
    omega = tri_solid_angle(P1, P2, P3) + tri_solid_angle(P1, P3, P4)
    return omega.sum() / (4.0 * np.pi)


def _hopf_test():
    t = np.linspace(0, 2 * np.pi, 400)
    # circle in z=0 around origin, radius 1
    A = np.c_[np.cos(t), np.sin(t), 0 * t]
    # circle in x=0 plane through (1,0,0) region: centred at (1,0,0), radius 1
    B = np.c_[1 + 0 * t, np.cos(t), np.sin(t)]
    return gauss_linking(A, B)


def _unlinked_test():
    t = np.linspace(0, 2 * np.pi, 400)
    A = np.c_[np.cos(t), np.sin(t), 0 * t]
    B = np.c_[3 + np.cos(t), 0 * t, np.sin(t)]
    return gauss_linking(A, B)


if __name__ == "__main__":
    print("Hopf test (expect |Lk|~1):", round(_hopf_test(), 4))
    print("Unlinked test (expect ~0):", round(_unlinked_test(), 4))
