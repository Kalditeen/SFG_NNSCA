"""JAX backend for Jacobi elliptic functions.

Kept in a separate module so importing ``sigs.jacobi`` does not eagerly import
JAX.  JAX registers interpreter-shutdown finalizers that can fire inside an
active SIGALRM timeout handler and raise an unraisable exception; lazy import
avoids that path for pure SymPy/NumPy runners.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import scipy.special as sc


def _ellipj_component(u, m, component):
    return float(sc.ellipj(float(u), float(m))[component])


def _jax_callback(u, m, component):
    return jax.pure_callback(
        lambda a, b: _ellipj_component(a, b, component),
        jax.ShapeDtypeStruct((), jnp.float64),
        u,
        m,
        vmap_method="sequential",
    )


@jax.custom_jvp
def jax_sn(u, m):
    return _jax_callback(u, m, 0)


@jax.custom_jvp
def jax_cn(u, m):
    return _jax_callback(u, m, 1)


@jax.custom_jvp
def jax_dn(u, m):
    return _jax_callback(u, m, 2)


@jax_sn.defjvp
def _jax_sn_jvp(primals, tangents):
    u, m = primals
    udot, _mdot = tangents
    return jax_sn(u, m), jax_cn(u, m) * jax_dn(u, m) * udot


@jax_cn.defjvp
def _jax_cn_jvp(primals, tangents):
    u, m = primals
    udot, _mdot = tangents
    return jax_cn(u, m), -jax_sn(u, m) * jax_dn(u, m) * udot


@jax_dn.defjvp
def _jax_dn_jvp(primals, tangents):
    u, m = primals
    udot, _mdot = tangents
    return jax_dn(u, m), -m * jax_sn(u, m) * jax_cn(u, m) * udot
