# FORK-FILE truststore-macos-anchor-cache
"""Backport upstream issue 145117: truststore's macOS CA list is converted once, not on every handshake."""
import pytest

from tests.agent.test_ssl_verify import _child_env, _private_https_server


@pytest.mark.platforms("macos")
def test_macos_handshakes_convert_a_ca_list_once(tmp_path):
    """truststore's macOS backend rebuilds a context's CA list as a CFArray on every
    handshake: hundreds of GIL-releasing ctypes calls, which a busy process turns
    into multi-second event-loop stalls. Repeat handshakes must reuse one array,
    still verify, and keep CoreFoundation reference counts balanced."""
    import subprocess
    import sys

    with _private_https_server(tmp_path) as (server, ca):
        script = """
import ctypes, socket, ssl, sys
import certifi
from truststore import _macos
real = _macos._der_certs_to_cf_cert_array
conversions = []
def counting(certs):
    if len(certs) >= 16:
        conversions.append(len(certs))
    return real(certs)
_macos._der_certs_to_cf_cert_array = counting
from agent.ssl_verify import install_truststore
assert install_truststore()
port, ca = int(sys.argv[1]), sys.argv[2]

def handshake(ctx):
    with socket.create_connection(('127.0.0.1', port), timeout=10) as raw:
        with ctx.wrap_socket(raw, server_hostname='127.0.0.1'):
            pass

trusted = ssl.create_default_context(cafile=certifi.where())
trusted.load_verify_locations(cafile=ca)
for _ in range(5):
    handshake(trusted)
assert conversions == [conversions[0]], conversions

cf = _macos.CoreFoundation
cf.CFGetRetainCount.argtypes = [ctypes.c_void_p]
cf.CFGetRetainCount.restype = ctypes.c_long
arrays = list(__import__('agent.ssl_verify', fromlist=['x'])._anchor_arrays.values())
assert len(arrays) == 1, arrays
before = cf.CFGetRetainCount(arrays[0])
for _ in range(5):
    handshake(trusted)
assert cf.CFGetRetainCount(arrays[0]) == before

untrusted = ssl.create_default_context(cafile=certifi.where())
try:
    handshake(untrusted)
except ssl.SSLCertVerificationError:
    pass
else:
    raise AssertionError('CA list without the private CA trusted it')
assert len(conversions) == 2, conversions
"""
        child = subprocess.run(
            [sys.executable, "-c", script, str(server.server_port), str(ca)],
            env=_child_env(tmp_path), capture_output=True, text=True, timeout=60, check=False,
        )
        assert child.returncode == 0, child.stdout + child.stderr


@pytest.mark.platforms("macos")
def test_macos_anchor_cache_stays_bounded_and_never_blocks_hits(tmp_path):
    """Concurrent misses must not grow the cache past its bound, and a slow
    uncached conversion must not hold the lock that cached handshakes need."""
    import subprocess
    import sys

    script = """
import ctypes, hashlib, ssl, threading
from concurrent.futures import ThreadPoolExecutor
import certifi
from truststore import _macos
roots = ssl.create_default_context(cafile=certifi.where()).get_ca_certs(binary_form=True)
lists = [roots[i:i + 16] for i in range(10)]
real = _macos._der_certs_to_cf_cert_array
barrier, paused, gate = threading.Barrier(9, timeout=20), threading.Event(), threading.Event()
mode = ['race']
def converter(certs):
    if mode[0] == 'race':
        barrier.wait()  # all nine misses pass the lookup before any inserts
    elif certs is lists[9]:
        paused.set()
        gate.wait()  # opened only by the test, after it checks the lock
    return real(certs)
_macos._der_certs_to_cf_cert_array = converter
from agent import ssl_verify
assert ssl_verify.install_truststore()
convert = _macos._der_certs_to_cf_cert_array
cf = _macos.CoreFoundation
cf.CFGetRetainCount.argtypes = [ctypes.c_void_p]
cf.CFGetRetainCount.restype = ctypes.c_long
cache = ssl_verify._anchor_arrays

with ThreadPoolExecutor(9) as pool:
    for array in list(pool.map(convert, lists[:9])):
        cf.CFRelease(array)
assert len(cache) == ssl_verify._ANCHOR_CACHE_MAX_ENTRIES, len(cache)
assert [cf.CFGetRetainCount(a) for a in cache.values()] == [1] * len(cache)

mode[0] = 'pause'
hit_list = next(l for l in lists[:9] if hashlib.sha256(b'\\0'.join(l)).digest() in cache)
miss = threading.Thread(target=lambda: cf.CFRelease(convert(lists[9])))
miss.start()
try:
    assert paused.wait(20)
    free = ssl_verify._anchor_arrays_lock.acquire(blocking=False)
    if free:
        ssl_verify._anchor_arrays_lock.release()
finally:
    gate.set()
    miss.join(20)
assert free, 'a full-cache conversion held the lock that cached hits need'
hit = convert(hit_list)
assert cf.CFGetRetainCount(hit) == 2
cf.CFRelease(hit)
assert len(cache) == ssl_verify._ANCHOR_CACHE_MAX_ENTRIES
"""
    child = subprocess.run(
        [sys.executable, "-c", script],
        env=_child_env(tmp_path), capture_output=True, text=True, timeout=120, check=False,
    )
    assert child.returncode == 0, child.stdout + child.stderr
