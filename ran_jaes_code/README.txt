RAN-JAES: code and raw results
Requirements: Python 3.12, numpy, scipy, scikit-learn, pandas; qiskit only for test_sim.py and routing.py.

Simulator
  qsim.py, qsim_n.py   exact statevector and density-matrix simulator (qsim_n: n qubits, amplitude damping)
  test_sim.py          validation against Qiskit
  routing.py           routed CX counts on a line coupling map (Qiskit router) -> routing.json

Experiments (seeds fixed; re-running a cell reproduces the stored rows)
  run_bench.py         4-qubit benchmark. Development tasks: iris,wine,wdbc,digits (bench.csv, 2,720 runs).
                       Held-out tasks: digits49,digits18,wine01 (bench_new.csv, 2,040 runs).
                       Example: python3 run_bench.py bench.csv 0,1,2,3,4,5,6,7,8,9 iris,wine,wdbc,digits
                       MAXFEV=900 gives the optimizer-budget check (bench900.csv).
  run_v2.py            saves trained parameters; depolarizing, amplitude-damping and routed noise (v2_n4.csv, v2_n6.csv; LITE=1 for 6 qubits)
  eval_extreme.py      strong-noise sweep on saved parameters (extreme_n4.csv)
  search_sim.py        compute-matched comparison of search methods on a result table
                       (search_main.csv, search_new.csv, search_pooled.csv)

Analysis
  analysis.py, analysis_tag.py, analysis_stress.py, analysis_v2.py, extra.py, search_stats.py
  analysis.txt, analysis_new.txt  printed outputs for the development and held-out tasks
