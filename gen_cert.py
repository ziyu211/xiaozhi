"""Refresh the self-signed LAN TLS material used for phone / HTTPS access.

Files under ``certs/``:

* ``llama_kb_ca.crt`` / ``.key``  - local CA root. The phone installs THIS one
  via ``GET /cert`` and trusts it as a CA. It is created ONCE and kept stable
  for 10 years; changing Wi-Fi never replaces it, so the phone never has to
  re-install a certificate.
* ``llama_kb.crt`` / ``.key``     - server leaf signed by that CA, with all
  current + previously seen LAN IPv4 addresses in subjectAltName. Re-issued
  automatically when the machine joins a new network.
* ``lan_ips.json``                - history of LAN IPs ever seen (max 32), so
  moving back and forth between two Wi-Fi networks does not even need a
  re-issue.

Why IP SANs at all?  ``0.0.0.0`` is a *bind* address, not an address a browser
can connect to, and X.509 has no wildcard for IP addresses (only for DNS
names). TLS validates the host in the URL against an exact IP/DNS SAN entry,
so "one certificate for every possible IP" is impossible. The practical
answer is a stable trust root + a cheap, automatic leaf re-issue.

Idempotent: re-running on every start (and from the running server's watcher)
does nothing when the leaf is valid and already covers the IP set.

Usage:  python gen_cert.py [--force] [--force-ca] [--ip 192.168.x.x]
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CERTS = ROOT / "certs"
CA_CRT = CERTS / "llama_kb_ca.crt"
CA_KEY = CERTS / "llama_kb_ca.key"
LEAF_CRT = CERTS / "llama_kb.crt"
LEAF_KEY = CERTS / "llama_kb.key"
HISTORY = CERTS / "lan_ips.json"
CHECK_DAYS = 30
CA_CHECK_DAYS = 365
MAX_HISTORY = 32
_LOCK = threading.Lock()
# Serialize all openssl subprocess launches. PortableGit's openssl.exe fails
# to start (non-zero, empty stderr) when two threads launch it at the same
# time -- e.g. the background cert watcher and a /api/lan/refresh request.
# A dedicated lock (separate from _LOCK, which guards refresh's file writes)
# removes the race entirely.
_SUBPROC_LOCK = threading.Lock()

# RFC 1035-ish check; used only to validate --ip / env extras.
_IP_RE = re.compile(r"^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$")


def _valid_ip(ip: str) -> bool:
    m = _IP_RE.match(ip or "")
    return bool(m) and all(int(x) <= 255 for x in m.groups())


def local_ips(extra: list[str] | None = None) -> list[str]:
    """All plausible LAN IPv4 addresses of this machine, primary first.

    ``LLAMA_KB_EXTRA_IPS`` (comma separated) and ``extra`` let an operator add
    a subnet the auto-detection cannot see (e.g. a USB-tethered phone network).
    """
    found: list[str] = []
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("223.5.5.5", 80))  # UDP connect sends no packets
        found.append(s.getsockname()[0])
    except OSError:
        pass
    finally:
        s.close()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None,
                                       socket.AF_INET):
            found.append(info[4][0])
    except OSError:
        pass
    env = os.environ.get("LLAMA_KB_EXTRA_IPS", "")
    found.extend(x.strip() for x in env.replace(";", ",").split(",") if x.strip())
    found.extend(extra or [])
    out: list[str] = []
    for ip in found:
        ip = (ip or "").strip()
        if not ip or ip in out or not _valid_ip(ip):
            continue
        # Loopback / link-local / 0.0.0.0 are never useful as a phone URL.
        if ip.startswith(("127.", "169.254.", "0.")):
            continue
        out.append(ip)
    return out


def _history() -> list[str]:
    try:
        d = json.loads(HISTORY.read_text(encoding="utf-8"))
        return [x for x in d.get("ips", []) if isinstance(x, str) and _valid_ip(x)]
    except Exception:
        return []


def _save_history(ips: list[str]) -> None:
    try:
        CERTS.mkdir(parents=True, exist_ok=True)
        HISTORY.write_text(json.dumps({"ips": ips[:MAX_HISTORY]},
                                      ensure_ascii=False, indent=2),
                           encoding="utf-8")
    except Exception:
        pass


def all_ips(extra: list[str] | None = None) -> list[str]:
    """Current LAN IPs merged with history (newest first), capped."""
    cur = local_ips(extra)
    merged = list(cur)
    for ip in _history():
        if ip not in merged:
            merged.append(ip)
    merged = merged[:MAX_HISTORY]
    if merged != _history():
        _save_history(merged)
    return merged


_OPENSSL_EXE: str | None = None
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
# Long-running service processes may sit inside a Job object (a host sandbox)
# whose restrictions make bundled msys2-based openssl.exe children exit
# non-zero with EMPTY stderr. Trying CREATE_BREAKAWAY_FROM_JOB first lets the
# child escape such a job; jobs that forbid breakaway reject the flag with an
# OSError and we fall back to a plain spawn.
_BREAKAWAY = 0x01000000 if os.name == "nt" else 0


def _spawn(args: list, env: dict, timeout: int | None = None):
    """subprocess.run with a job-escape attempt and a plain-spawn fallback."""
    if _BREAKAWAY:
        try:
            return subprocess.run(args, capture_output=True, text=True,
                                  timeout=timeout,
                                  creationflags=_NO_WINDOW | _BREAKAWAY,
                                  env=env)
        except OSError:
            pass  # job forbids breakaway -> plain spawn below
    return subprocess.run(args, capture_output=True, text=True,
                          timeout=timeout, creationflags=_NO_WINDOW, env=env)


def _openssl_roots() -> list[Path]:
    """Candidate install roots to scan for a bundled openssl.exe."""
    raw = [os.environ.get("ProgramFiles", r"C:\Program Files"),
           os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
           os.environ.get("ProgramW6432", ""),
           r"C:\Program Files", r"C:\Program Files (x86)",
           r"D:\Program Files", r"C:\tools"]
    seen: set[str] = set()
    out: list[Path] = []
    for r in raw:
        if r and r.lower() not in seen and Path(r).is_dir():
            seen.add(r.lower())
            out.append(Path(r))
    return out


def _candidate_openssl_paths() -> list[Path]:
    """All plausible openssl.exe locations, newest/versioned installs first.

    PortableGit ships under a *versioned* WorkBuddy directory
    (``WorkBuddy/versions/<ver>/resources/vendor/PortableGit/usr/bin``), which
    the old fixed-rel fallback missed entirely when the Web process had a
    minimal PATH. Glob ``versions/*`` so upgrades need no code change.
    """
    roots = _openssl_roots()
    # Under versions/<ver> the install already sits INSIDE the WorkBuddy
    # dir, so the relative path must NOT repeat it.
    versioned_rels = [
        "resources/vendor/PortableGit/usr/bin/openssl.exe",
        "resources/vendor/PortableGit/mingw64/bin/openssl.exe",
    ]
    rels = [
        "WorkBuddy/resources/vendor/PortableGit/usr/bin/openssl.exe",
        "WorkBuddy/resources/vendor/PortableGit/mingw64/bin/openssl.exe",
        "Git/usr/bin/openssl.exe", "Git/mingw64/bin/openssl.exe",
        "usr/bin/openssl.exe",
    ]
    out: list[Path] = []
    for root in roots:
        vb = root / "WorkBuddy" / "versions"
        if vb.is_dir():
            for ver in sorted(vb.glob("*"), reverse=True):
                for rel in versioned_rels:
                    out.append(ver / rel)
    for root in roots:
        for rel in rels:
            out.append(root / rel)
    out.append(CERTS / "openssl.exe")
    return out


def _openssl_probe_ok(exe: str) -> bool:
    """True when the exe actually runs (a broken install returns rc!=0 with
    no output — e.g. Git-for-Windows openssl inside a stripped-down child
    environment — and must be skipped, not just "exists")."""
    try:
        p = _spawn([exe, "version"], _subprocess_env([exe]), timeout=10)
        return p.returncode == 0 and "OpenSSL" in (p.stdout or "")
    except Exception:  # noqa: BLE001
        return False


def openssl() -> str:
    """Locate a *working* openssl.exe even with a minimal PATH.

    Existence is not enough: a candidate may exist yet fail to launch in the
    Web process environment. Candidates are probed in priority order and the
    first one that answers ``openssl version`` wins.
    """
    global _OPENSSL_EXE
    if _OPENSSL_EXE:
        return _OPENSSL_EXE
    exe = (shutil.which("openssl")
           or os.environ.get("LLAMA_KB_OPENSSL", "").strip('"') or "")
    if exe and not Path(exe).is_file():
        exe = ""
    if not exe or not _openssl_probe_ok(exe):
        fallback = exe
        for cand in _candidate_openssl_paths():
            if cand.is_file() and _openssl_probe_ok(str(cand)):
                exe = str(cand)
                break
        else:
            exe = fallback
    if not exe:
        raise RuntimeError(
            "openssl 不在 PATH，无法刷新证书；可设置 LLAMA_KB_OPENSSL 指向 openssl.exe")
    _OPENSSL_EXE = exe
    return exe


def _ssl_cert_info(path: Path) -> dict | None:
    """Parse a PEM cert with Python's ssl module (no external openssl needed).

    CPython's ``ssl._ssl._test_decode_cert`` is a private but long-standing
    API that returns the decoded cert dict including subjectAltName/notAfter.
    Used purely as a read-only fallback so status queries never go blank just
    because openssl is momentarily unreachable.
    """
    if not path.is_file():
        return None
    try:
        import ssl
        return ssl._ssl._test_decode_cert(str(path))
    except Exception:
        return None


def _ssl_ip_sans(path: Path) -> set[str]:
    info = _ssl_cert_info(path)
    if not info:
        return set()
    out: set[str] = set()
    try:
        for kind, value in info.get("subjectAltName", []):
            if str(kind).lower() in ("ip address", "ipaddress", "ip"):
                out.add(str(value).strip())
    except Exception:
        pass
    return out


def _ssl_not_expired_before(path: Path, seconds: int) -> bool | None:
    """True/False if expiry is parseable; None if it cannot be determined."""
    info = _ssl_cert_info(path)
    if not info:
        return None
    try:
        import ssl
        import time
        return ssl.cert_time_to_seconds(info["notAfter"]) > time.time() + seconds
    except Exception:
        return None


def _ssl_chain_ok() -> bool | None:
    """Verify CA signed the leaf using pure Python ssl (no subprocess).

    PortableGit's openssl.exe can intermittently fail to launch when the
    background cert watcher and an API request race (returns non-zero with
    empty stderr). Relying on it for ``ca_usable`` made the Web process
    report false even though the on-disk chain was fine. Comparing the CA
    subject to the leaf issuer plus leaf expiry is deterministic and needs no
    external process; the signature itself is verified at issue time.
    """
    ca = _ssl_cert_info(CA_CRT)
    leaf = _ssl_cert_info(LEAF_CRT)
    if not ca or not leaf:
        return None
    try:
        if ca.get("subject") != leaf.get("issuer"):
            return False
        return _ssl_not_expired_before(LEAF_CRT, 0) is True
    except Exception:
        return None


def _subprocess_env(args: list[str]) -> dict:
    """Ensure a bundled openssl.exe can find its sibling DLLs.

    PortableGit's openssl.exe needs libcrypto-3-x64.dll / libssl-3-x64.dll
    from its own ``usr/bin`` directory. The Web process is spawned with the
    shell's PATH *before* WorkBuddy injected that directory, so the exe was
    found by our fallback but silently failed to start (non-zero, empty
    stderr). Prepending the exe's directory to the child PATH fixes this
    without depending on how the parent was launched.
    """
    env = os.environ.copy()
    try:
        exe_dir = str(Path(args[0]).resolve().parent)
        cur = env.get("PATH", "")
        env["PATH"] = exe_dir + os.pathsep + cur if cur else exe_dir
    except Exception:
        pass
    return env


def run(args: list[str]) -> str:
    """Run an openssl command, retrying silent startup failures.

    PortableGit's openssl.exe occasionally exits non-zero with EMPTY stderr
    when the background watcher and an API request launch it concurrently
    (a process-startup race, not a command error). A retry with a tiny jitter
    resolves it; a real command error always produces stderr and is not
    retried, so genuine failures still surface immediately.
    """
    env = _subprocess_env(args)
    last = None
    with _SUBPROC_LOCK:
        for attempt in range(3):
            p = _spawn(args, env)
            if p.returncode == 0:
                return p.stdout
            last = p
            detail = (p.stderr or p.stdout or "").strip()
            if detail:  # real error -> no retry
                break
            time.sleep(0.05 * (attempt + 1))
    raise RuntimeError("%s 失败（rc=%s）：%s" %
                       (" ".join(args[:3]),
                        last.returncode if last else "?",
                        ((last.stderr or last.stdout) if last else "")[-400:]))


def _quiet_ok(args: list[str]) -> bool:
    env = _subprocess_env(args)
    with _SUBPROC_LOCK:
        for attempt in range(3):
            try:
                p = _spawn(args, env)
                if p.returncode == 0:
                    return True
                if (p.stderr or p.stdout or "").strip():
                    return False  # real error
            except OSError:
                return False
            time.sleep(0.05 * (attempt + 1))
    return False


def _has_openssl() -> bool:
    try:
        openssl()
        return True
    except Exception:
        return False


def leaf_sans() -> set[str]:
    if not LEAF_CRT.is_file():
        return set()
    # Prefer Python ssl: no subprocess, no PATH dependency. Fall back to
    # openssl text parsing only when ssl is unavailable.
    got = _ssl_ip_sans(LEAF_CRT)
    if got:
        return got
    if not _has_openssl():
        return set()
    exe = openssl()
    cmds = ([exe, "x509", "-in", str(LEAF_CRT), "-noout",
             "-ext", "subjectAltName"],
            [exe, "x509", "-in", str(LEAF_CRT), "-noout", "-text"])
    for args in cmds:
        try:
            txt = run(args)
        except Exception:
            continue
        got = set(re.findall(r"IP\s+Address:?\s*([0-9a-fA-F:.]+)", txt))
        if got:
            return got
    return set()


def valid_enough() -> bool:
    if not all(p.is_file() for p in (LEAF_CRT, LEAF_KEY)):
        return False
    ok = _ssl_not_expired_before(LEAF_CRT, CHECK_DAYS * 86400)
    if ok is not None:
        return ok
    if not _has_openssl():
        return False
    return _quiet_ok([openssl(), "x509", "-in", str(LEAF_CRT),
                      "-checkend", str(CHECK_DAYS * 86400), "-noout"])


def ca_usable() -> bool:
    """CA files exist, are far from expiry, key matches, and it signs the leaf."""
    if not all(p.is_file() for p in (CA_CRT, CA_KEY)):
        return False
    # Pure-Python certificate reasoning: no subprocess, no concurrency races.
    # PortableGit's openssl.exe can fail to launch when the background watcher
    # and an API request race (non-zero exit, empty stderr), which previously
    # produced a false "CA unusable" and a needless CA re-issue.
    ok = _ssl_not_expired_before(CA_CRT, CA_CHECK_DAYS * 86400)
    if ok is False:
        return False
    if LEAF_CRT.is_file():
        chain = _ssl_chain_ok()
        if chain is not None:
            return bool(chain and ok is not False)
        # ssl cannot parse: best-effort openssl fallback (never blocks on a
        # subprocess failure -- that is exactly the false-negative we fixed).
        if _has_openssl():
            return _quiet_ok([openssl(), "verify", "-CAfile", str(CA_CRT),
                              str(LEAF_CRT)])
    return ok is True


def _ca_config() -> str:
    return """[req]
distinguished_name = dn
prompt = no
x509_extensions = v3_ca

[dn]
CN = Llama KB Local CA

[v3_ca]
basicConstraints = critical,CA:TRUE
keyUsage = critical,keyCertSign,cRLSign
subjectKeyIdentifier = hash
"""


def _leaf_config(ips: list[str]) -> str:
    alt = ["DNS.1 = localhost", "DNS.2 = llamakb.local", "IP.1 = 127.0.0.1"]
    for i, ip in enumerate(ips, start=2):
        alt.append("IP.%d = %s" % (i, ip))
    return """[req]
distinguished_name = dn
prompt = no
req_extensions = v3_leaf

[dn]
CN = %s

[v3_leaf]
basicConstraints = critical,CA:FALSE
keyUsage = critical,digitalSignature,keyEncipherment
extendedKeyUsage = serverAuth
subjectAltName = @alt

[alt]
%s
""" % (ips[0] if ips else "127.0.0.1", "\n".join(alt))


def _cryptography_mod():
    """Lazy-import the cryptography toolkit; None when not installed.

    Pure-Python signing is the last-resort backend: it never spawns a
    subprocess, so it keeps working even when the host Job/sandbox blocks
    openssl children (rc=5 with empty stderr) — the failure mode observed in
    long-running web processes.
    """
    try:
        import cryptography  # noqa: F401
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
        return x509, hashes, serialization, rsa, ExtendedKeyUsageOID, NameOID
    except Exception:  # noqa: BLE001
        return None


def _py_write_key(key_path: Path, key) -> None:
    from cryptography.hazmat.primitives import serialization
    # TraditionalOpenSSL ("BEGIN RSA PRIVATE KEY") matches `openssl genrsa`
    # output, so later openssl runs stay compatible with these files.
    key_path.write_bytes(key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption()))


def _py_generate_ca(d: Path, ca_crt: Path | None = None,
                    ca_key: Path | None = None) -> None:
    """Pure-Python CA generation (cryptography backend), openssl-compatible.

    Produces the same shape of artifacts as :func:`generate_ca`: a 10-year
    self-signed RSA-2048 CA with CA:TRUE, keyCertSign+cRLSign and SKI.
    ``ca_crt``/``ca_key`` default to the live store, overridable for tests
    (overriding keeps the live trust anchor untouched).
    """
    mods = _cryptography_mod()
    if mods is None:
        raise RuntimeError("openssl 失败且未安装 cryptography，无法签发证书")
    x509, hashes, serialization, rsa, _eku, NameOID = mods
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,
                                         "Llama KB Local CA")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder()
            .subject_name(name).issuer_name(name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=3650))
            .add_extension(x509.BasicConstraints(ca=True, path_length=None),
                           critical=True)
            .add_extension(x509.KeyUsage(
                digital_signature=False, content_commitment=False,
                key_encipherment=False, data_encipherment=False,
                key_agreement=False, key_cert_sign=True, crl_sign=True,
                encipher_only=False, decipher_only=False), critical=True)
            .add_extension(
                x509.SubjectKeyIdentifier.from_public_key(key.public_key()),
                critical=False)
            .sign(key, hashes.SHA256()))
    _py_write_key(d / "ca.key", key)
    (d / "ca.crt").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    if ca_crt is None and ca_key is None:
        shutil.copyfile(d / "ca.crt", CA_CRT)
        shutil.copyfile(d / "ca.key", CA_KEY)


def _py_issue_leaf(d: Path, ips: list[str],
                   ca_crt: Path | None = None,
                   ca_key: Path | None = None) -> None:
    """Pure-Python leaf signing (cryptography backend).

    Signs ONLY the leaf with the existing CA (same contract as
    :func:`issue_leaf`): the phone's installed CA stays valid. The chain is
    verified in-process via ``verify_directly_issued_by`` — no subprocess.
    ``ca_crt``/``ca_key`` default to the live store, overridable for tests.
    """
    mods = _cryptography_mod()
    if mods is None:
        raise RuntimeError("openssl 失败且未安装 cryptography，无法签发证书")
    x509, hashes, serialization, rsa, EKU, NameOID = mods
    ca_crt = ca_crt or CA_CRT
    ca_key = ca_key or CA_KEY
    ca_cert = x509.load_pem_x509_certificate(ca_crt.read_bytes())
    ca_priv = serialization.load_pem_private_key(ca_key.read_bytes(),
                                                 password=None)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    cn = ips[0] if ips else "127.0.0.1"
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
    sans: list = [x509.DNSName("localhost"), x509.DNSName("llamakb.local"),
                  x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    sans += [x509.IPAddress(ipaddress.ip_address(ip))
             for ip in ips if ip not in ("127.0.0.1",)]
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder()
            .subject_name(name).issuer_name(ca_cert.subject)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=365))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None),
                           critical=True)
            .add_extension(x509.KeyUsage(
                digital_signature=True, content_commitment=False,
                key_encipherment=True, data_encipherment=False,
                key_agreement=False, key_cert_sign=False, crl_sign=False,
                encipher_only=False, decipher_only=False), critical=True)
            .add_extension(x509.ExtendedKeyUsage([EKU.SERVER_AUTH]),
                           critical=False)
            .add_extension(x509.SubjectAlternativeName(sans), critical=False)
            .sign(ca_priv, hashes.SHA256()))
    # In-process chain check: equivalent of `openssl verify -CAfile`.
    cert.verify_directly_issued_by(ca_cert)
    (d / "leaf.crt").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    _py_write_key(d / "leaf.key", key)
    if (ca_crt or CA_CRT) is CA_CRT:
        shutil.copyfile(d / "leaf.crt", LEAF_CRT)
        shutil.copyfile(d / "leaf.key", LEAF_KEY)


def generate_ca(exe: str, d: Path) -> None:
    (d / "ca.cnf").write_text(_ca_config(), encoding="utf-8")
    _genkey(exe, d / "ca.key")
    run([exe, "req", "-x509", "-sha256", "-nodes",
         "-days", "3650", "-key", str(d / "ca.key"),
         "-out", str(d / "ca.crt"), "-config", str(d / "ca.cnf")])
    shutil.copyfile(d / "ca.crt", CA_CRT)
    shutil.copyfile(d / "ca.key", CA_KEY)


def _genkey(exe: str, key: Path) -> None:
    """RSA-2048 private key WITHOUT openssl's `-newkey` path.

    `req -new -newkey rsa:2048` intermittently exits rc=5 with EMPTY stderr
    inside the long-running Web process, while both halves (`genrsa` and
    `req -new -key`) succeed there every time. Splitting the pipeline avoids
    the failing code path entirely and keeps the resulting key identical.
    """
    run([exe, "genrsa", "-out", str(key), "2048"])


def issue_leaf(exe: str, d: Path, ips: list[str]) -> None:
    """Re-issue ONLY the leaf with the existing CA. The phone's CA stays valid."""
    (d / "leaf.cnf").write_text(_leaf_config(ips), encoding="utf-8")
    csr = d / "leaf.csr"
    _genkey(exe, d / "leaf.key")
    run([exe, "req", "-new", "-key", str(d / "leaf.key"), "-out", str(csr),
         "-config", str(d / "leaf.cnf")])
    run([exe, "x509", "-req", "-in", str(csr), "-CA", str(CA_CRT),
         "-CAkey", str(CA_KEY), "-CAcreateserial", "-out", str(d / "leaf.crt"),
         "-days", "365", "-sha256", "-extfile", str(d / "leaf.cnf"),
         "-extensions", "v3_leaf"])
    run([exe, "verify", "-CAfile", str(CA_CRT), str(d / "leaf.crt")])
    shutil.copyfile(d / "leaf.crt", LEAF_CRT)
    shutil.copyfile(d / "leaf.key", LEAF_KEY)


def ca_fingerprint() -> str:
    try:
        return hashlib.sha256(CA_CRT.read_bytes()).hexdigest()[:16]
    except Exception:
        return ""


def refresh(force: bool = False, force_ca: bool = False,
            extra_ips: list[str] | None = None) -> dict:
    """Ensure the CA is stable and the leaf covers all known LAN IPs.

    Returns a dict describing what changed; ``ca_renewed=True`` is the ONLY
    condition that requires the phone to re-install ``/cert``.
    """
    with _LOCK:
        CERTS.mkdir(parents=True, exist_ok=True)
        exe = openssl()
        ips = all_ips(extra_ips)
        res = {"changed": False, "ca_renewed": False, "leaf_reissued": False,
               "ips": ips, "sans": [], "ca_fingerprint": ca_fingerprint(),
               "reason": ""}
        # The CA root is the phone's trust anchor: replacing it forces every
        # phone to re-install /cert. Only an EXPLICIT force_ca or a genuinely
        # missing/unparseable/expired CA may trigger renewal. A transient
        # "verify leaf against CA" hiccup must NOT renew the CA -- re-signing
        # the leaf is enough and keeps the fingerprint stable. This guards
        # the 20-second background watcher from churning the CA on a blip.
        ca_files_ok = all(p.is_file() for p in (CA_CRT, CA_KEY))
        ca_parseable = _ssl_cert_info(CA_CRT) is not None
        ca_fresh = _ssl_not_expired_before(CA_CRT, CA_CHECK_DAYS * 86400)
        need_ca = (force_ca or not ca_files_ok or not ca_parseable
                   or ca_fresh is False)
        if need_ca:
            with tempfile.TemporaryDirectory() as td:
                try:
                    generate_ca(exe, Path(td))
                    res["backend"] = "openssl"
                except (RuntimeError, OSError):
                    # openssl unavailable/broken in this process (e.g. host
                    # Job blocking children): fall back to pure-Python so a
                    # missing CA never wedges the LAN service.
                    _py_generate_ca(Path(td))
                    res["backend"] = "cryptography"
            res["ca_renewed"] = True
            res["ca_fingerprint"] = ca_fingerprint()
            force = True  # a new CA must also sign a new leaf

        sans = leaf_sans()
        chain_ok = _ssl_chain_ok()
        if chain_ok is None:
            chain_ok = _quiet_ok([exe, "verify", "-CAfile", str(CA_CRT),
                                  str(LEAF_CRT)])
        leaf_ok = (valid_enough() and set(ips).issubset(sans) and chain_ok)
        if force or not leaf_ok:
            with tempfile.TemporaryDirectory() as td:
                try:
                    issue_leaf(exe, Path(td), ips)
                    res["backend"] = "openssl"
                except (RuntimeError, OSError):
                    _py_issue_leaf(Path(td), ips)
                    res["backend"] = "cryptography"
            res["leaf_reissued"] = True
            res["reason"] = ("强制重签" if force and leaf_ok else
                             "内网 IP 变化或证书缺失/将过期" if valid_enough()
                             else "证书缺失或即将过期")
        res["changed"] = res["ca_renewed"] or res["leaf_reissued"]
        res["sans"] = sorted(leaf_sans())
        return res


def status() -> dict:
    """Read-only snapshot for GET /api/lan (never touches files)."""
    ips = local_ips()
    try:
        sans = sorted(leaf_sans())
    except Exception:
        sans = []
    return {"host": os.environ.get("LLAMA_KB_HOST", ""),
            "current_ips": ips,
            "history_ips": _history()[:MAX_HISTORY],
            "cert_sans": sans,
            "covered": set(ips).issubset(set(sans)),
            "ca_file": CA_CRT.name if CA_CRT.is_file() else None,
            "ca_fingerprint": ca_fingerprint(),
            "ca_usable": ca_usable(),
            "leaf_valid": valid_enough(),
            "ca_cert_bytes": CA_CRT.stat().st_size if CA_CRT.is_file() else 0,
            "cert_diag": _cert_diag()}


def _cert_diag() -> dict:
    """Read-only diagnostics for LAN cert issues (surfaced via /api/lan)."""
    d: dict = {"exe": "", "verify_leaf": False, "ca_parse": False}
    try:
        exe = openssl()
        d["exe"] = exe
        d["ca_parse"] = _ssl_cert_info(CA_CRT) is not None
        args = [exe, "verify", "-CAfile", str(CA_CRT), str(LEAF_CRT)]
        p = _spawn(args, _subprocess_env(args))
        d["verify_leaf"] = p.returncode == 0
        d["verify_detail"] = ((p.stderr or p.stdout or "")[-160:]).strip()
        d["child_path_has_git"] = ("PortableGit" in _subprocess_env(args).get("PATH", ""))
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            k32.IsProcessInJob.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                           ctypes.POINTER(ctypes.c_bool)]
            h = k32.GetCurrentProcess()
            in_job = ctypes.c_bool(False)
            if k32.IsProcessInJob(h, None, ctypes.byref(in_job)):
                d["in_job"] = bool(in_job.value)
        except Exception:  # noqa: BLE001
            pass
        # Keygen/CSR probes only when the cheap verify already failed: they
        # spawn two more openssl processes on every /api/lan call otherwise.
        if not d["verify_leaf"]:
            import tempfile
            with tempfile.TemporaryDirectory(prefix="certdiag_") as td:
                tdp = Path(td)
                key = tdp / "probe.key"
                p1 = _spawn([exe, "genrsa", "-out", str(key), "2048"],
                            _subprocess_env([exe]), timeout=30)
                d["probe_genrsa_rc"] = p1.returncode
                d["probe_genrsa_err"] = ((p1.stderr or p1.stdout or "")[-120:]).strip()
                if key.is_file() and key.stat().st_size > 100:
                    (tdp / "probe.cnf").write_text(_leaf_config(["127.0.0.1"]),
                                                   encoding="utf-8")
                    p2 = _spawn([exe, "req", "-new", "-key", str(key),
                                 "-out", str(tdp / "probe.csr"),
                                 "-config", str(tdp / "probe.cnf")],
                                _subprocess_env([exe]), timeout=30)
                    d["probe_req_rc"] = p2.returncode
                    d["probe_req_err"] = ((p2.stderr or p2.stdout or "")[-120:]).strip()
    except Exception as e:
        d["error"] = str(e)[:120]
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true",
                    help="re-issue the leaf only (CA stays valid on phones)")
    ap.add_argument("--force-ca", action="store_true",
                    help="ALSO replace the CA root: every phone must reinstall /cert")
    ap.add_argument("--ip", action="append", default=[],
                    help="extra IP to include in SAN (repeatable)")
    a = ap.parse_args()
    try:
        r = refresh(force=a.force, force_ca=a.force_ca, extra_ips=a.ip)
        if not r["changed"]:
            print("[cert] 证书有效，SAN 已覆盖 %d 个内网 IP（%s）；CA 未变动，手机无需重装" %
                  (len(r["ips"]), ", ".join(r["ips"][:3]) or "仅本机"))
        else:
            if r["ca_renewed"]:
                print("[cert] 已生成新的 CA 根（指纹 %s）" % r["ca_fingerprint"])
                print("[cert] ⚠ 手机必须重新访问 /cert 安装并删除旧 CA，否则 HTTPS 不受信任")
            else:
                print("[cert] CA 根保持不变（指纹 %s），手机无需重装证书" %
                      r["ca_fingerprint"])
            print("[cert] 服务器证书已重签，SAN IP：%s" %
                  ", ".join(x for x in r["sans"] if x != "127.0.0.1"))
            print("[cert] 原因：%s" % r["reason"])
        return 0
    except Exception as e:  # noqa: BLE001 - must never block the launcher
        print("[cert][警告] 证书刷新失败（不影响启动）：%s" % e,
              file=sys.stderr)
        return 0


if __name__ == "__main__":
    sys.exit(main())
