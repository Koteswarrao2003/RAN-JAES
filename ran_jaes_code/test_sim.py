import numpy as np, warnings
warnings.filterwarnings('ignore')
from qsim import *
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator
rng = np.random.default_rng(0)

def to_qiskit(gates, theta, x):
    qc = QuantumCircuit(4)
    X = x[None, :]
    for name, q, src, coef in gates:
        if name == 'cx': qc.cx(*q)
        elif name == 'h': qc.h(q[0])
        else:
            a = float(angle(src, coef, theta, X)[0]) if src[0] != 'p' else float(angle(src, coef, theta, X))
            getattr(qc, name)(a, q[0])
    return qc

def qk_to_mine(v):
    return v.reshape(2,2,2,2).transpose(3,2,1,0).reshape(16)

cands = build_candidates()
print('n candidates', len(cands))
# 1) every candidate: my statevector == qiskit statevector (exact)
maxerr = 0
for c in cands:
    allg = c['enc_gates'] + c['ans_gates']
    th = rng.uniform(-3, 3, c['n_params']); x = rng.uniform(0, np.pi, 4)
    init = np.zeros((1,16), complex); init[0,0] = 1
    mine = run_sv(allg, th, x[None,:], init)[0]
    qk = qk_to_mine(Statevector.from_instruction(to_qiskit(allg, th, x)).data)
    maxerr = max(maxerr, np.abs(mine - qk).max())
print('max |sv_mine - sv_qiskit| over all candidates:', maxerr)

# 2) native Qiskit library circuits vs mine
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes, EfficientSU2
x = rng.uniform(0, np.pi, 4)
for reps in (1, 2):
    fm = ZZFeatureMap(4, reps=reps, entanglement='linear').assign_parameters(x)
    qk = qk_to_mine(Statevector.from_instruction(fm).data)
    init = np.zeros((1,16), complex); init[0,0] = 1
    mine = run_sv(enc_zz(reps), None, x[None,:], init)[0]
    print(f'ZZFeatureMap reps={reps} overlap', abs(np.vdot(qk, mine)))
for nm, lib, fn in [('RealAmplitudes', RealAmplitudes, ans_ra), ('EfficientSU2', EfficientSU2, ans_esu2)]:
    for reps in (1, 2, 3):
        g, n = fn(reps)
        qc = lib(4, reps=reps, entanglement='linear')
        th = rng.uniform(-3, 3, n)
        assert qc.num_parameters == n, (nm, qc.num_parameters, n)
        qc = qc.assign_parameters(th)
        U_qk = Operator(qc).data  # little-endian
        # build my U as columns
        out = run_sv(g, th, None, np.eye(16, dtype=complex))  # out[k,i]=U_ik
        U_mine = out.T
        P = np.zeros((16,16))
        for i in range(16):
            b = [(i>>s)&1 for s in range(4)]  # qiskit little-endian bits q0..q3
            j = sum(b[k] << (3-k) for k in range(4))
            P[j, i] = 1
        U_qk_my = P @ U_qk @ P.T
        # compare up to global phase
        ph = np.vdot(U_qk_my.ravel(), U_mine.ravel()); ph /= abs(ph)
        print(nm, reps, 'params', n, 'cx', qc.decompose().count_ops().get('cx',0), 'mine cx', sum(1 for gg in g if gg[0]=='cx'),
              'max err', np.abs(U_qk_my*ph - U_mine).max())

# 3) density matrix: noiseless equals statevector <Z0>; trace preserved; noise shrinks signal
c = [c for c in cands if c['name']=='ZZ1+ESU2' + '2'][0]
allg = c['enc_gates'] + c['ans_gates']
th = rng.uniform(-3, 3, c['n_params']); X = rng.uniform(0, np.pi, (6,4))
init = np.zeros((6,16), complex); init[:,0] = 1
sv = run_sv(allg, th, X, init)
ez_sv = (np.abs(sv)**2) @ Z0
ez_dm0 = run_dm_ez(allg, th, X, 0.0, 0.0)
print('DM noiseless vs SV max err', np.abs(ez_sv - ez_dm0).max())
for p2 in (0.005, 0.01, 0.02):
    e = run_dm_ez(allg, th, X, p2/10, p2)
    print('p2', p2, 'mean |<Z0>| ideal', np.abs(ez_sv).mean().round(3), 'noisy', np.abs(e).mean().round(3))
# 4) single-gate depolarizing check: RY(0) on |0>, X-error fidelity: <Z> -> 1-4p/3
e = run_dm_ez([('ry',(0,),('x',0),1.0)], None, np.zeros((1,4)), 0.03, 0.0)
print('1q depol <Z> expect', 1-4*0.03/3, 'got', e)
e = run_dm_ez([('cx',(0,1),None,0.0)], None, np.zeros((1,4)), 0.0, 0.03)
print('2q depol on |00> after CX: <Z0> expect', 1-0.03*(1-0)*(16/15)*(1/2)*(2) if False else '', 'got', e)
