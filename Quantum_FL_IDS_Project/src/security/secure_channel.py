"""Hybrid Post-Quantum + Classical Secure Channel.
Implements:
1. Classical: X25519 ECDH + Ed25519 Authentication + AES-256-GCM.
2. Post-Quantum: ML-KEM-768 (Kyber-768, FIPS 203) + ML-DSA-65 (Dilithium3, FIPS 204) + AES-256-GCM.
3. Hybrid (Recommended): (X25519 + ML-KEM-768) dual KDF combination via HKDF-SHA256,
   with dual Ed25519 + ML-DSA-65 authentication for both Uplink (Local Update) and Downlink (Global Broadcast).
"""
from __future__ import annotations
import os
import time
import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from cryptography.hazmat.primitives.asymmetric import ed25519

# Domain-separated Authenticated Associated Data (AAD)
AAD_DEFAULT = b'quantum-fl-ids-v1'
AAD_UPLINK = b'quantum-fl-ids-uplink-local-update-v1'
AAD_DOWNLINK = b'quantum-fl-ids-downlink-global-broadcast-v1'


def derive_key(shared_secret: bytes, info: bytes = b'QFL-IDS') -> bytes:
    """HKDF-SHA256 key derivation yielding 256-bit (32 bytes) symmetric key."""
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=info).derive(shared_secret)


def derive_hybrid_key(ss_classical: bytes, ss_pqc: bytes) -> bytes:
    """Combines classical (ECDH) and post-quantum (ML-KEM) secrets via HKDF-SHA256."""
    combined = ss_classical + ss_pqc
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b'QFL-IDS-HYBRID-SESSION-v1').derive(combined)


def encrypt_weights(weights, key: bytes, aad: bytes = AAD_UPLINK) -> bytes:
    """Encrypt float weights array with AES-256-GCM with 12-byte IV and 16-byte MAC tag."""
    raw = np.asarray(weights, dtype=np.float32).tobytes()
    nonce = os.urandom(12)
    ct = AESGCM(key).encrypt(nonce, raw, aad)
    return nonce + ct


def decrypt_weights(payload: bytes, key: bytes, aad: bytes = AAD_UPLINK, n_weights: int | None = 24) -> np.ndarray:
    """Decrypt and verify AES-256-GCM ciphertext payload, returning 64-bit numpy weights."""
    if len(payload) < 28:
        raise ValueError("Payload too short for AES-GCM (nonce + tag required)")
    nonce, ct = payload[:12], payload[12:]
    raw = AESGCM(key).decrypt(nonce, ct, aad)
    arr = np.frombuffer(raw, dtype=np.float32)
    if n_weights is not None and len(arr) != n_weights:
        raise ValueError(f'Expected {n_weights} weights, got {len(arr)}')
    return arr.astype(np.float64)


def encrypt_client_update(weights, key: bytes) -> bytes:
    """Client -> Server Uplink transmission."""
    return encrypt_weights(weights, key, aad=AAD_UPLINK)


def decrypt_client_update(payload: bytes, key: bytes, n_weights: int | None = 24) -> np.ndarray:
    """Server receives and decrypts Client Uplink transmission."""
    return decrypt_weights(payload, key, aad=AAD_UPLINK, n_weights=n_weights)


def encrypt_server_broadcast(weights, key: bytes) -> bytes:
    """Server -> Client Downlink transmission."""
    return encrypt_weights(weights, key, aad=AAD_DOWNLINK)


def decrypt_server_broadcast(payload: bytes, key: bytes, n_weights: int | None = 24) -> np.ndarray:
    """Client receives and decrypts Server Downlink broadcast."""
    return decrypt_weights(payload, key, aad=AAD_DOWNLINK, n_weights=n_weights)


def classical_x25519_session():
    """Classical ECDH session establishment using X25519."""
    t = time.perf_counter()
    client_priv = X25519PrivateKey.generate()
    server_priv = X25519PrivateKey.generate()
    ss_client = client_priv.exchange(server_priv.public_key())
    ss_server = server_priv.exchange(client_priv.public_key())
    assert ss_client == ss_server
    elapsed = (time.perf_counter() - t) * 1000
    return derive_key(ss_client, info=b'QFL-IDS-CLASSICAL'), elapsed, 32


def mlkem768_session():
    """Pure Post-Quantum KEM session establishment using ML-KEM-768 (FIPS 203)."""
    try:
        from kyber_py.ml_kem import ML_KEM_768
    except ImportError as e:
        raise ImportError('kyber-py is required for ML-KEM-768. Run: pip install kyber-py') from e
    t = time.perf_counter()
    ek, dk = ML_KEM_768.keygen()
    ss_client, ct = ML_KEM_768.encaps(ek)
    ss_server = ML_KEM_768.decaps(dk, ct)
    assert ss_client == ss_server
    elapsed = (time.perf_counter() - t) * 1000
    return derive_key(ss_client, info=b'QFL-IDS-PQC'), elapsed, len(ct)


def hybrid_session():
    """Hybrid Post-Quantum + Classical session establishment (X25519 + ML-KEM-768)."""
    try:
        from kyber_py.ml_kem import ML_KEM_768
    except ImportError as e:
        raise ImportError('kyber-py is required for ML-KEM-768. Run: pip install kyber-py') from e

    t = time.perf_counter()
    c_xpriv = X25519PrivateKey.generate()
    s_xpriv = X25519PrivateKey.generate()
    ss_classical_c = c_xpriv.exchange(s_xpriv.public_key())
    ss_classical_s = s_xpriv.exchange(c_xpriv.public_key())
    assert ss_classical_c == ss_classical_s

    ek, dk = ML_KEM_768.keygen()
    ss_pqc_c, ct = ML_KEM_768.encaps(ek)
    ss_pqc_s = ML_KEM_768.decaps(dk, ct)
    assert ss_pqc_c == ss_pqc_s

    key_c = derive_hybrid_key(ss_classical_c, ss_pqc_c)
    key_s = derive_hybrid_key(ss_classical_s, ss_pqc_s)
    assert key_c == key_s
    elapsed = (time.perf_counter() - t) * 1000
    wire_bytes = 32 + len(ct)
    return key_c, elapsed, wire_bytes


def create_session(mode: str = 'hybrid'):
    """Factory helper to establish session keys according to cryptographic mode."""
    mode_lower = mode.lower()
    if mode_lower in ('classical', 'x25519'):
        return classical_x25519_session()
    elif mode_lower in ('pqc', 'mlkem', 'ml-kem-768'):
        return mlkem768_session()
    elif mode_lower in ('hybrid', 'hybrid-pqc', 'x25519+mlkem'):
        return hybrid_session()
    else:
        raise ValueError(f"Unknown cryptographic mode '{mode}'. Choose 'classical', 'pqc', or 'hybrid'.")


class HybridSigner:
    """Real Hybrid Ed25519 + ML-DSA-65 (FIPS 204) digital signatures via pqcrypto."""

    def __init__(self):
        try:
            from pqcrypto.sign import ml_dsa_65
        except ImportError as e:
            raise ImportError("Real ML-DSA-65 signatures require pqcrypto.") from e
        self._mldsa = ml_dsa_65
        self.ed_priv = ed25519.Ed25519PrivateKey.generate()
        self.ed_pub = self.ed_priv.public_key()
        self.pq_pub, self.pq_priv = self._mldsa.keygen()

    def sign(self, message: bytes) -> bytes:
        sig_ed = self.ed_priv.sign(message)
        sig_pq = self._mldsa.sign(self.pq_priv, message)
        return len(sig_ed).to_bytes(2, 'big') + sig_ed + len(sig_pq).to_bytes(4, 'big') + sig_pq

    def verify(self, message: bytes, signature: bytes) -> bool:
        try:
            if len(signature) < 6:
                return False
            n_ed = int.from_bytes(signature[:2], 'big')
            p = 2 + n_ed
            if n_ed <= 0 or len(signature) < p + 4:
                return False
            n_pq = int.from_bytes(signature[p:p + 4], 'big')
            sig_ed = signature[2:p]
            sig_pq = signature[p + 4:p + 4 + n_pq]
            if n_pq <= 0 or len(sig_pq) != n_pq or p + 4 + n_pq != len(signature):
                return False
            self.ed_pub.verify(sig_ed, message)
            res = self._mldsa.verify(self.pq_pub, message, sig_pq)
            return True if res is None else bool(res)
        except Exception:
            return False


def benchmark_pqc_operations(n_clients: int = 5, n_weights: int = 40, trials: int = 10):
    """Measure real execution time and wire bytes across Classical, Pure PQC, and Hybrid PQC."""
    from pqcrypto.sign import ml_dsa_65
    dummy_w = np.linspace(-1.0, 1.0, n_weights, dtype=np.float64)

    # 1. KEM handshake timings (per client & 5-client federation)
    kem_rows = []
    for scheme, fn in [
        ('X25519 (Legacy Classical)', classical_x25519_session),
        ('ML-KEM-768 (Pure PQC, FIPS 203)', mlkem768_session),
        ('Hybrid (X25519 + ML-KEM-768)', hybrid_session),
    ]:
        times = []
        wire_b = 0
        for _ in range(trials):
            _, t_ms, b = fn()
            times.append(t_ms)
            wire_b = b
        kem_rows.append({
            'operation': scheme,
            'category': 'Key Exchange',
            'time_ms_per_client': float(np.mean(times)),
            'time_ms_5clients': float(np.mean(times) * n_clients),
            'std_ms': float(np.std(times)),
            'bytes_per_client': int(wire_b),
            'bytes_5clients': int(wire_b * n_clients),
        })

    # 2. Signatures (Ed25519, ML-DSA-65, Hybrid) + AES-256-GCM payload
    key, _, _ = hybrid_session()
    payload = encrypt_client_update(dummy_w, key)

    ed_priv = ed25519.Ed25519PrivateKey.generate()
    ed_pub = ed_priv.public_key()
    pq_pub, pq_priv = ml_dsa_65.keygen()
    h_signer = HybridSigner()

    # Ed25519 Sign+Verify
    t_ed = []
    ed_sig_bytes = 0
    for _ in range(trials):
        t0 = time.perf_counter()
        s = ed_priv.sign(payload)
        ed_pub.verify(s, payload)
        t_ed.append((time.perf_counter() - t0) * 1000)
        ed_sig_bytes = len(s)
    kem_rows.append({
        'operation': 'Ed25519 Sign+Verify',
        'category': 'Signature',
        'time_ms_per_client': float(np.mean(t_ed)),
        'time_ms_5clients': float(np.mean(t_ed) * n_clients),
        'std_ms': float(np.std(t_ed)),
        'bytes_per_client': int(ed_sig_bytes),
        'bytes_5clients': int(ed_sig_bytes * n_clients),
    })

    # ML-DSA-65 Sign+Verify
    t_pq = []
    pq_sig_bytes = 0
    for _ in range(trials):
        t0 = time.perf_counter()
        s = ml_dsa_65.sign(pq_priv, payload)
        ml_dsa_65.verify(pq_pub, payload, s)
        t_pq.append((time.perf_counter() - t0) * 1000)
        pq_sig_bytes = len(s)
    kem_rows.append({
        'operation': 'ML-DSA-65 Sign+Verify (FIPS 204)',
        'category': 'Signature',
        'time_ms_per_client': float(np.mean(t_pq)),
        'time_ms_5clients': float(np.mean(t_pq) * n_clients),
        'std_ms': float(np.std(t_pq)),
        'bytes_per_client': int(pq_sig_bytes),
        'bytes_5clients': int(pq_sig_bytes * n_clients),
    })

    # Hybrid Ed25519+ML-DSA-65 Sign+Verify
    t_hyb = []
    hyb_sig_bytes = 0
    for _ in range(trials):
        t0 = time.perf_counter()
        s = h_signer.sign(payload)
        assert h_signer.verify(payload, s)
        t_hyb.append((time.perf_counter() - t0) * 1000)
        hyb_sig_bytes = len(s)
    kem_rows.append({
        'operation': 'Hybrid Sig (Ed25519+ML-DSA-65)',
        'category': 'Signature',
        'time_ms_per_client': float(np.mean(t_hyb)),
        'time_ms_5clients': float(np.mean(t_hyb) * n_clients),
        'std_ms': float(np.std(t_hyb)),
        'bytes_per_client': int(hyb_sig_bytes),
        'bytes_5clients': int(hyb_sig_bytes * n_clients),
    })

    # AES-256-GCM Encrypt+Decrypt
    t_aes = []
    for _ in range(trials):
        t0 = time.perf_counter()
        ct = encrypt_client_update(dummy_w, key)
        _ = decrypt_client_update(ct, key, n_weights=n_weights)
        t_aes.append((time.perf_counter() - t0) * 1000)
    kem_rows.append({
        'operation': 'AES-256-GCM Enc+Dec',
        'category': 'Symmetric Cipher',
        'time_ms_per_client': float(np.mean(t_aes)),
        'time_ms_5clients': float(np.mean(t_aes) * n_clients),
        'std_ms': float(np.std(t_aes)),
        'bytes_per_client': int(len(payload)),
        'bytes_5clients': int(len(payload) * n_clients),
    })

    return kem_rows
