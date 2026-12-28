"""The only network boundary. Bind the TLS connection to a checked public address."""

from __future__ import annotations

import hashlib
import http.client
import ipaddress
import socket
import ssl
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from jepa_pusht.errors import FileFailure, Invalid, fail
from jepa_pusht.provenance import HASH, reservation, sha256_file, sibling


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        fail("E_FETCH", "deadline")
    return min(30.0, remaining)


def _public_address(host: str) -> str:
    entries = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    if not entries:
        fail("E_FETCH", "destination")
    for *_, address in entries:
        ip = ipaddress.ip_address(address[0])
        if not ip.is_global or ip.is_multicast:
            fail("E_FETCH", "destination")
    return str(entries[0][4][0])


def _receive(url: str, partial: Path, expected: str, size: int, deadline: float) -> None:
    for redirects in range(6):
        parts = urlsplit(url)
        if (
            parts.scheme != "https"
            or not parts.hostname
            or parts.username is not None
            or parts.password is not None
            or parts.port not in (443, None)
        ):
            fail("E_FETCH", "redirect")
        host = parts.hostname
        ip = _public_address(host)
        conn = http.client.HTTPSConnection(host, timeout=_remaining(deadline))
        try:
            # Use the verified IP on the wire, and the original hostname for TLS and Host.
            with socket.create_connection((ip, 443), timeout=_remaining(deadline)) as raw:
                tls = ssl.create_default_context().wrap_socket(raw, server_hostname=host)
                conn.sock = tls
                target = parts.path or "/"
                if parts.query:
                    target += "?" + parts.query
                conn.request("GET", target, headers={"Accept-Encoding": "identity"})
                with conn.getresponse() as response:
                    if response.status in (301, 302, 303, 307, 308):
                        location = response.getheader("Location")
                        if not location or redirects >= 5:
                            fail("E_FETCH", "redirect")
                        url = urljoin(url, location)
                        continue
                    if response.status != 200:
                        transient = response.status == 429 or 500 <= response.status < 600
                        raise FileFailure("E_FETCH", "http", transient=transient)
                    length = response.getheader("Content-Length")
                    if length is not None and int(length) != size:
                        fail("E_INTEGRITY", "length")
                    h = hashlib.sha256()
                    seen = 0
                    with partial.open("wb") as stream:
                        while not response.isclosed():
                            tls.settimeout(_remaining(deadline))
                            chunk = response.read1(min(1 << 20, size - seen + 1))
                            if not chunk:
                                break
                            seen += len(chunk)
                            if seen > size:
                                fail("E_INTEGRITY", "length")
                            stream.write(chunk)
                            h.update(chunk)
                    if seen != size or h.hexdigest() != expected:
                        fail("E_INTEGRITY", "digest")
                    _remaining(deadline)
                    return
        finally:
            conn.close()


def fetch_verified(url: str, dest: Path, sha256: str, size: int) -> Path:
    if type(size) is not int or size <= 0 or not HASH.fullmatch(sha256):
        fail("E_CONFIG", "pin")
    if urlsplit(url).netloc != "huggingface.co" or not url.startswith("https://huggingface.co/"):
        fail("E_FETCH", "origin")
    with reservation(dest):
        if dest.is_symlink():
            fail("E_CONFIG", "symlink")
        if dest.is_file() and dest.stat().st_size == size and sha256_file(dest) == sha256:
            return dest
        deadline = time.monotonic() + 600
        for attempt in range(3):
            try:
                with sibling(dest) as tmp:
                    _receive(url, tmp, sha256, size, deadline)
                return dest
            except (ValueError, UnicodeError) as exc:
                if isinstance(exc, Invalid):
                    raise
                raise FileFailure("E_FETCH", "response") from exc
            except FileFailure as exc:
                if not exc.retryable or attempt == 2:
                    raise
            except (TimeoutError, ConnectionResetError) as exc:
                if attempt == 2:
                    raise FileFailure("E_FETCH", "timeout", transient=True) from exc
            except (
                socket.gaierror,
                ConnectionError,
                ssl.SSLError,
                http.client.HTTPException,
            ) as exc:
                raise FileFailure("E_FETCH", "transport") from exc
            time.sleep(min(2**attempt, _remaining(deadline)))
    fail("E_FETCH", "attempts")
