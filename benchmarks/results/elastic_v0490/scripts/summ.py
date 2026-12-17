import json,sys,statistics as st,math
rows=[json.loads(l) for f in sys.argv[1:] for l in open(f) if l.strip().startswith('{')]
rnd=None
for r in rows:
    if 'round' in r: rnd=r['round']; load=r['load']; continue
    x=r['samples_ns']; n=len(x); mu=st.mean(x); sd=st.stdev(x); med=st.median(x)
    half=2.045*sd/math.sqrt(n)  # t_{0.975,29}
    rsd=sd/mu*100; ciw=2*half/mu*100
    print(f"{rnd:6} load={load:5} {r['side']:18} m={r['m']:3} n={n} mean {mu/1e6:8.3f} ms median {med/1e6:8.3f} CI95 [{(mu-half)/1e6:.3f},{(mu+half)/1e6:.3f}] rsd {rsd:5.2f}% ciw {ciw:5.2f}% {'PASS' if rsd<5 and ciw<5 else 'FAIL-NOISY'}")
