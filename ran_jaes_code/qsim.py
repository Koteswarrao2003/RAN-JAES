"""
Minimal exact simulator + circuit library for the RAN-JAES benchmark (4 qubits).

Circuits are lists of gates: (name, qubits, src, coef)
  name  in {'h','ry','rz','p','cx'}
  src   None | ('p', i) trainable parameter | ('x', j) feature | ('zz', j, k) (pi-x_j)(pi-x_k)
  angle = coef * value(src)
Qubit 0 is the most significant bit of the basis index.
RZ and P are treated as virtual (error-free) gates in the noise model.
"""
import numpy as np
from math import pi
from itertools import product

NQ = 4
DIM = 16
Z0 = np.array([1.0 if ((i >> 3) & 1) == 0 else -1.0 for i in range(DIM)])
VIRTUAL = ('rz', 'p')
H_MAT = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


def _perm_cx(c, t):
    p = np.arange(DIM)
    for i in range(DIM):
        if (i >> (3 - c)) & 1:
            p[i] = i ^ (1 << (3 - t))
    return p


PERM = {(c, t): _perm_cx(c, t) for c in range(NQ) for t in range(NQ) if c != t}


def gate_matrix(name, ang):
    if name == 'h':
        return H_MAT
    ang = np.asarray(ang, dtype=float)
    shp = ang.shape + (2, 2)
    M = np.zeros(shp, dtype=complex)
    if name == 'ry':
        c, s = np.cos(ang / 2), np.sin(ang / 2)
        M[..., 0, 0] = c; M[..., 0, 1] = -s; M[..., 1, 0] = s; M[..., 1, 1] = c
    elif name == 'rz':
        M[..., 0, 0] = np.exp(-0.5j * ang); M[..., 1, 1] = np.exp(0.5j * ang)
    elif name == 'p':
        M[..., 0, 0] = 1.0; M[..., 1, 1] = np.exp(1j * ang)
    else:
        raise ValueError(name)
    return M


def angle(src, coef, theta, X):
    k = src[0]
    if k == 'p':
        return coef * theta[src[1]]
    if k == 'x':
        return coef * X[:, src[1]]
    if k == 'zz':
        return coef * (pi - X[:, src[1]]) * (pi - X[:, src[2]])
    raise ValueError(k)


_LET = 'abcdefghijklmnopqrstuvwxy'


def _apply_axis(arr, M, ax):
    if M.ndim == 2:
        out = np.tensordot(M, arr, axes=([1], [ax]))
        return np.moveaxis(out, 0, ax)
    inp = ['z'] + list(_LET[:arr.ndim - 1])
    out = inp.copy()
    inp[ax] = 'J'; out[ax] = 'I'
    return np.einsum('zIJ,' + ''.join(inp) + '->' + ''.join(out), M, arr)


def run_sv(gates, theta, X, init):
    """Noise-free evolution of rows of init (K,16). Returns (K,16)."""
    s = np.array(init, dtype=complex)
    K = s.shape[0]
    for name, q, src, coef in gates:
        if name == 'cx':
            s = s[:, PERM[q]]
        else:
            M = gate_matrix(name, None if name == 'h' else angle(src, coef, theta, X)) if name != 'h' else H_MAT
            s = _apply_axis(s.reshape(K, 2, 2, 2, 2), M, q[0] + 1).reshape(K, DIM)
    return s


def _depol1(r8, q, lam):
    i00 = [slice(None)] * 9; i00[1 + q] = 0; i00[5 + q] = 0
    i11 = [slice(None)] * 9; i11[1 + q] = 1; i11[5 + q] = 1
    i00, i11 = tuple(i00), tuple(i11)
    t = r8[i00] + r8[i11]
    new = (1 - lam) * r8
    new[i00] += (lam / 2) * t
    new[i11] += (lam / 2) * t
    return new


def _depol2(r8, c, t, lam):
    idxs = []
    for i, j in product((0, 1), (0, 1)):
        ix = [slice(None)] * 9
        ix[1 + c] = i; ix[1 + t] = j; ix[5 + c] = i; ix[5 + t] = j
        idxs.append(tuple(ix))
    tr = sum(r8[ix] for ix in idxs)
    new = (1 - lam) * r8
    for ix in idxs:
        new[ix] += (lam / 4) * tr
    return new


def run_dm_ez(gates, theta, X, p1, p2):
    """Density-matrix evolution with depolarizing noise after each physical gate.
    p1, p2 = total Pauli error probability per 1q / 2q gate. Returns <Z0> per sample (B,)."""
    B = X.shape[0]
    rho = np.zeros((B, DIM, DIM), dtype=complex)
    rho[:, 0, 0] = 1.0
    for name, q, src, coef in gates:
        if name == 'cx':
            perm = PERM[q]
            rho = rho[:, perm][:, :, perm]
            if p2 > 0:
                rho = _depol2(rho.reshape(B, *(2,) * 8), q[0], q[1], 16 * p2 / 15).reshape(B, DIM, DIM)
        else:
            M = H_MAT if name == 'h' else gate_matrix(name, angle(src, coef, theta, X))
            r8 = rho.reshape(B, *(2,) * 8)
            r8 = _apply_axis(r8, M, 1 + q[0])
            r8 = _apply_axis(r8, np.conj(M), 5 + q[0])
            if p1 > 0 and name not in VIRTUAL:
                r8 = _depol1(r8, q[0], 4 * p1 / 3)
            rho = r8.reshape(B, DIM, DIM)
    diag = np.einsum('bii->bi', rho).real
    return diag @ Z0


# ---------------------------------------------------------------- encodings
def enc_ang():
    return [('ry', (j,), ('x', j), 1.0) for j in range(NQ)]


def enc_zf(reps):
    g = []
    for _ in range(reps):
        g += [('h', (j,), None, 0.0) for j in range(NQ)]
        g += [('p', (j,), ('x', j), 2.0) for j in range(NQ)]
    return g


def enc_zz(reps):
    g = []
    for _ in range(reps):
        g += [('h', (j,), None, 0.0) for j in range(NQ)]
        g += [('p', (j,), ('x', j), 2.0) for j in range(NQ)]
        for j, k in [(0, 1), (1, 2), (2, 3)]:
            g += [('cx', (j, k), None, 0.0), ('p', (k,), ('zz', j, k), 2.0), ('cx', (j, k), None, 0.0)]
    return g


# ------------------------------------------------------------------ ansatz
def ans_ra(reps, off=0):
    g, k = [], off
    for _ in range(reps):
        for q in range(NQ):
            g.append(('ry', (q,), ('p', k), 1.0)); k += 1
        g += [('cx', (q, q + 1), None, 0.0) for q in range(NQ - 1)]
    for q in range(NQ):
        g.append(('ry', (q,), ('p', k), 1.0)); k += 1
    return g, k - off


def ans_esu2(reps, off=0):
    g, k = [], off
    def layer():
        nonlocal k
        for q in range(NQ):
            g.append(('ry', (q,), ('p', k), 1.0)); k += 1
        for q in range(NQ):
            g.append(('rz', (q,), ('p', k), 1.0)); k += 1
    for _ in range(reps):
        layer()
        g += [('cx', (q, q + 1), None, 0.0) for q in range(NQ - 1)]
    layer()
    return g, k - off


def ans_sel(reps, off=0):
    g, k = [], off
    for l in range(reps):
        for q in range(NQ):
            g.append(('rz', (q,), ('p', k), 1.0)); k += 1
            g.append(('ry', (q,), ('p', k), 1.0)); k += 1
            g.append(('rz', (q,), ('p', k), 1.0)); k += 1
        rng = (l % (NQ - 1)) + 1
        g += [('cx', (i, (i + rng) % NQ), None, 0.0) for i in range(NQ)]
    return g, k - off


def ans_cry(reps, off=0):
    g, k = [], off
    for _ in range(reps):
        for q in range(NQ):
            g.append(('ry', (q,), ('p', k), 1.0)); k += 1
        for q in range(NQ - 1):
            # CRY(theta) = RY(theta/2) . CX . RY(-theta/2) . CX  on target
            g += [('ry', (q + 1,), ('p', k), 0.5), ('cx', (q, q + 1), None, 0.0),
                  ('ry', (q + 1,), ('p', k), -0.5), ('cx', (q, q + 1), None, 0.0)]
            k += 1
    for q in range(NQ):
        g.append(('ry', (q,), ('p', k), 1.0)); k += 1
    return g, k - off


ANS = {'RA': ans_ra, 'ESU2': ans_esu2, 'SEL': ans_sel, 'CRY': ans_cry}


def depth_of(gates):
    t = [0] * NQ
    for name, q, _, _ in gates:
        m = max(t[i] for i in q) + 1
        for i in q:
            t[i] = m
    return max(t)


def build_candidates():
    cands = []
    encs = [('ANG', 'ANG', enc_ang()), ('ZF1', 'ZF', enc_zf(1)), ('ZF2', 'ZF', enc_zf(2)),
            ('ZZ1', 'ZZ', enc_zz(1)), ('ZZ2', 'ZZ', enc_zz(2))]
    for en, ef, eg in encs:
        for af, fn in ANS.items():
            for r in (1, 2, 3):
                ag, npar = fn(r)
                cands.append(dict(name=f'{en}+{af}{r}', enc=en, enc_fam=ef, ans=f'{af}{r}', ans_fam=af,
                                  interleaved=False, enc_gates=eg, ans_gates=ag, n_params=npar))
    for L in (2, 3):
        for af, fn in ANS.items():
            gates, off = [], 0
            for _ in range(L):
                gates += [('ry', (j,), ('x', j), 1.0) for j in range(NQ)]
                ag, npar = fn(1, off)
                gates += ag; off += npar
            cands.append(dict(name=f'DRU{L}+{af}1', enc=f'DRU{L}', enc_fam='DRU', ans=f'{af}1', ans_fam=af,
                              interleaved=True, enc_gates=[], ans_gates=gates, n_params=off))
    for c in cands:
        allg = c['enc_gates'] + c['ans_gates']
        c['g2'] = sum(1 for g in allg if g[0] == 'cx')
        c['g1'] = sum(1 for g in allg if g[0] not in ('cx',) + VIRTUAL)
        c['g1v'] = sum(1 for g in allg if g[0] in VIRTUAL)
        c['depth'] = depth_of(allg)
    return cands
