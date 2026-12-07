"""Loaded by every Python of this repo (scripts/env.sh puts scripts/net on PYTHONPATH).

Prefer IPv4: on networks with broken IPv6 (eduroam here) Python tries the IPv6 address first and hangs until it
times out, so Hugging Face logins and uploads never get through while curl works. IPv6 addresses stay available,
listed after the IPv4 ones.
"""
import socket

_getaddrinfo = socket.getaddrinfo


def _ipv4_first(*args, **kwargs):
    res = _getaddrinfo(*args, **kwargs)
    return sorted(res, key=lambda r: r[0] != socket.AF_INET)


socket.getaddrinfo = _ipv4_first
