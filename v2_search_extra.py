"""Additional baselines, ablations and analyses requested in review (works for CIFAR, ImageNet and LLMs).

All methods use the same Oracle (same evaluation budget, same cache, same hard cost constraint) as the
methods in ``v2_search``. Methods marked *probe-informed* receive the same 2L+1 single-layer probes as
ABC-Q, paid from their evaluation budget, and the same surrogate-guided feasibility repair.

Baselines
---------
* ``ga_seed``     GA with ABC-Q's knapsack seeding and surrogate repair (fair GA; no learning, no screening).
* ``cmaes_seed``  CMA-ES whose mean starts at the knapsack (MCKP) solution, with surrogate repair.
* ``sa_ga``       surrogate-assisted GA: knapsack seeding + online ridge-to-prior surrogate + pre-screening
                  of K x pop offspring (the same memes as ABC-Q with a GA as the search engine).
* ``ma_ga``       memetic GA: knapsack seeding + Lamarckian local search with real evaluations
                  (budget-neutral moves around the best individual).
* ``bo_ts``       Bayesian optimisation with a Bayesian additive (first-order) model, prior = probes,
                  Thompson sampling, acquisition optimised exactly by MCKP (BOCS-style).
* ``bo_gp``       Bayesian optimisation with a Gaussian process (exponential Hamming kernel, probe-informed
                  prior mean, hyper-parameters by marginal likelihood), expected improvement over
                  budget-neutral neighbours of the incumbents and perturbed MCKP solutions.
* ``itmckp``      iterated MCKP: refit the surrogate on all data, re-solve the knapsack exactly, perturb when
                  the solution was already evaluated. No population, no neighbourhood search.

ABC-Q variants
--------------
``abc_v2``, ``abc_v2_<ablation>`` with ablation in {noscreen, nolearn, noknap, noshare, hc, fisher}, and
hyper-parameter overrides ``abc_v2@N=24,K=1`` (any keyword of ``v2_search.run_abc_v2``).
``abc_v2_fisher`` replaces the measured probes by the HAWQ-style Fisher proxy (no probe evaluations; two
evaluations calibrate its scale), i.e. ABC-Q *without probes*.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

import v2_search as S

PROBE_INFORMED = {"ga_seed", "cmaes_seed", "sa_ga", "ma_ga", "bo_ts", "bo_gp", "itmckp"}
ABC_SUFFIX = {"_noscreen": {"screen": False}, "_nolearn": {"learn": False}, "_noknap": {"knapsack_init": False},
              "_noshare": {"share": False}, "_hc": {"N": 1, "share": False}, "_K1": {"K": 1}, "_K12": {"K": 12},
              "_fisher": {}}


def parse(method: str) -> Tuple[str, str, Dict]:
    """-> (base, ablation suffix, keyword overrides)."""
    name, _, over = method.partition("@")
    kw: Dict = {}
    for item in filter(None, over.split(",")):
        k, v = item.split("=")
        kw[k] = float(v) if "." in v else (int(v) if v.lstrip("-").isdigit() else v)
    if name.startswith("abc_v2"):
        suf = name[len("abc_v2"):]
        if suf not in ABC_SUFFIX and suf != "":
            raise ValueError(method)
        kw = {**ABC_SUFFIX.get(suf, {}), **kw}
        return "abc_v2", suf, kw
    return name, "", kw


def handles(method: str) -> bool:
    base, _, _ = parse(method)
    return base in PROBE_INFORMED or base == "abc_v2"


def needs_probes(method: str) -> bool:
    base, suf, _ = parse(method)
    return base in PROBE_INFORMED or (base == "abc_v2" and suf != "_fisher")


# ------------------------------------------------------------------------------------------ helpers
def _top() -> int:
    return len(S.BITS) - 1


def _clean(w: np.ndarray) -> np.ndarray:
    w = w.copy()
    w[:, _top()] = 0.0
    return w


def perturbed_mckp(w: np.ndarray, oracle: S.Oracle, rng, noise: float) -> np.ndarray:
    wn = w * (np.exp(noise * rng.randn(*w.shape)) if noise > 0 else 1.0)
    return S.mckp(_clean(wn), oracle.cost, oracle.B)


def project(c: np.ndarray, oracle: S.Oracle, w: np.ndarray, frozen: Optional[int] = None) -> np.ndarray:
    c = S.surrogate_repair(c, oracle, w, frozen=frozen)
    return S.surrogate_fill(c, oracle, w, frozen=frozen)


def bn_move(c: np.ndarray, oracle: S.Oracle, w: np.ndarray, rng) -> np.ndarray:
    """Budget-neutral move: one layer one level up/down, rest projected onto the budget boundary."""
    n = c.copy()
    d = int(rng.randint(len(c)))
    j = S.BIT_IDX[int(c[d])]
    top = _top()
    if j == 0:
        j2 = 1
    elif j == top:
        j2 = top - 1
    else:
        j2 = j + (1 if rng.rand() < 0.5 else -1)
    n[d] = S.BITS[j2]
    return project(n, oracle, w, frozen=d)


def fresh(w, oracle: S.Oracle, rng, level: int) -> np.ndarray:
    """A new candidate after a stall: knapsack solutions of increasingly perturbed surrogates
    (noise 0.5, 1, 2), then a random feasible configuration."""
    if level < 3:
        return perturbed_mckp(w, oracle, rng, 0.5 * 2 ** level)
    return S.random_repair(rng.choice(S.BITS, size=len(w)), oracle, rng)


def _seed_population(w0, oracle, rng, pop, noise=0.5):
    P = [perturbed_mckp(w0, oracle, rng, 0.0)]
    while len(P) < pop:
        P.append(perturbed_mckp(w0, oracle, rng, noise))
    return P


# ------------------------------------------------------------------------------------------ GA family
def run_ga_family(oracle: S.Oracle, L: int, rng, acc_top: float, delta: np.ndarray, pop: int = 20,
                  learn: bool = False, screen_K: int = 1, ls_steps: int = 0, pc: float = 0.9, tour: int = 3,
                  elite: int = 2) -> None:
    sur = S.AdditiveSurrogate(acc_top, delta, alpha=1.0)
    pm = 1.0 / L

    def refit():
        if learn:
            sur.fit([h[0] for h in oracle.history], [h[1] for h in oracle.history])

    def child(P, F):
        def sel():
            idx = rng.choice(len(P), size=tour, replace=False)
            return P[idx[int(np.argmax([F[k] for k in idx]))]]
        a, b = sel(), sel()
        c = np.where(rng.rand(L) < 0.5, a, b) if rng.rand() < pc else a.copy()
        for d in np.where(rng.rand(L) < pm)[0]:
            c[d] = rng.choice([x for x in S.BITS if x != c[d]])
        return project(c, oracle, sur.w)

    try:
        P = _seed_population(sur.w, oracle, rng, pop)
        F = [oracle(c) for c in P]
        refit()
        stall = 0
        while True:
            n0 = oracle.n
            order = np.argsort(F)[::-1]
            newP = [P[k].copy() for k in order[:elite]]
            need = pop - elite
            if screen_K > 1:
                cands, seen = [], set()
                for _ in range(need * screen_K * 3):
                    c = child(P, F)
                    key = c.tobytes()
                    if key not in seen and key not in oracle.cache:
                        seen.add(key)
                        cands.append(c)
                    if len(cands) >= need * screen_K:
                        break
                cands.sort(key=lambda c: -sur.predict(c))
                newP += cands[:need]
            while len(newP) < pop:
                newP.append(child(P, F))
            P = newP
            F = [oracle(c) for c in P]
            if ls_steps:
                b = int(np.argmax(F))
                for _ in range(ls_steps):
                    n = bn_move(P[b], oracle, sur.w, rng)
                    f = oracle(n)
                    if f > F[b]:
                        P[b], F[b] = n, f
            refit()
            stall = stall + 1 if oracle.n == n0 else 0
            if stall:  # population converged onto evaluated points: inject fresh, escalating seeds
                for k in range(elite, pop):
                    P[k] = fresh(sur.w, oracle, rng, min(stall - 1 + k % 2, 3))
                F = [oracle(c) for c in P]
    except S.BudgetExhausted:
        pass


def run_cmaes_seed(oracle: S.Oracle, L: int, rng, seed: int, acc_top: float, delta: np.ndarray) -> None:
    import cma
    w0 = _clean(delta)
    top = _top()

    def to_cfg(z):
        return S.BITS[np.clip(np.round(np.clip(z, 0, top)), 0, top).astype(np.int64)]

    x0_cfg = perturbed_mckp(w0, oracle, rng, 0.0)
    x0 = np.array([S.BIT_IDX[int(b)] for b in x0_cfg], dtype=float)
    restarts = 0
    try:
        while True:
            es = cma.CMAEvolutionStrategy(x0, 0.5, {"bounds": [0, top], "seed": int(seed) * 100 + restarts + 1,
                                                    "verbose": -9, "verb_log": 0})
            idle = 0
            while not es.stop() and idle < 30:
                n0 = oracle.n
                Z = es.ask()
                es.tell(Z, [-oracle(project(to_cfg(np.asarray(z)), oracle, w0)) for z in Z])
                idle = idle + 1 if oracle.n == n0 else 0
            restarts += 1
            x0 = np.array([S.BIT_IDX[int(b)] for b in fresh(w0, oracle, rng, min(restarts - 1, 3))], dtype=float)
    except S.BudgetExhausted:
        pass


# ------------------------------------------------------------------------------------------ iterated MCKP
def run_itmckp(oracle: S.Oracle, L: int, rng, acc_top: float, delta: np.ndarray, noise: float = 0.5) -> None:
    sur = S.AdditiveSurrogate(acc_top, delta, alpha=1.0)
    try:
        while True:
            sur.fit([h[0] for h in oracle.history], [h[1] for h in oracle.history])
            c = perturbed_mckp(sur.w, oracle, rng, 0.0)
            tries = 0
            while c.tobytes() in oracle.cache and tries < 20:
                c = perturbed_mckp(sur.w, oracle, rng, noise)
                tries += 1
            level = 1
            while c.tobytes() in oracle.cache:
                c = fresh(sur.w, oracle, rng, min(level, 3))
                level += 1
            oracle(c)
    except S.BudgetExhausted:
        pass


# ------------------------------------------------------------------------------------------ Bayesian optimisation
def run_bo_ts(oracle: S.Oracle, L: int, rng, acc_top: float, delta: np.ndarray) -> None:
    """Thompson sampling with a Bayesian first-order (additive) model; exact MCKP acquisition."""
    sur = S.AdditiveSurrogate(acc_top, delta, alpha=1.0)
    w0 = delta[:, :_top()].reshape(-1)
    sp2 = max(float(np.var(w0)), 1e-8)
    sn2 = sp2 * 1e-2
    try:
        it = 0
        while True:
            X = sur.features(np.array([h[0] for h in oracle.history]))
            y = acc_top - np.array([h[1] for h in oracle.history])
            A = X.T @ X / sn2 + np.eye(X.shape[1]) / sp2
            Lc = np.linalg.cholesky(A + 1e-9 * np.eye(A.shape[0]))
            mu = np.linalg.solve(A, X.T @ y / sn2 + w0 / sp2)
            if it % 10 == 0:  # noise variance from MAP residuals
                sn2 = max(float(np.mean((y - X @ mu) ** 2)), sp2 * 1e-4)
            c = None
            for _ in range(10):
                z = rng.randn(len(mu))
                ws = mu + np.linalg.solve(Lc.T, z)
                w = np.zeros_like(delta)
                w[:, :_top()] = ws.reshape(L, _top())
                cand = S.mckp(w, oracle.cost, oracle.B)
                if cand.tobytes() not in oracle.cache:
                    c = cand
                    break
            if c is None:
                wmu = np.zeros_like(delta)
                wmu[:, :_top()] = mu.reshape(L, _top())
                c = bn_move(oracle.best_cfg if oracle.best_cfg is not None else S.mckp(wmu, oracle.cost, oracle.B),
                            oracle, wmu, rng)
                level = 0
                while c.tobytes() in oracle.cache:
                    c = fresh(wmu, oracle, rng, min(level, 3))
                    level += 1
            oracle(c)
            it += 1
    except S.BudgetExhausted:
        pass


def run_bo_gp(oracle: S.Oracle, L: int, rng, acc_top: float, delta: np.ndarray, n_cand: int = 120) -> None:
    """GP-BO: exponential Hamming kernel, probe-informed prior mean, EI over structured candidates."""
    from scipy.stats import norm
    w0 = _clean(delta)
    prior = S.AdditiveSurrogate(acc_top, w0, alpha=1.0)
    idx = lambda c: np.array([S.BIT_IDX[int(b)] for b in c], dtype=np.int16)
    ells = [max(1.0, L / k) for k in (32, 16, 8, 4, 2)]
    state = {"ell": L / 8.0}

    def kern(A, B, ell):
        H = (A[:, None, :] != B[None, :, :]).sum(-1)
        return np.exp(-H / ell)

    def fit(Xi, r, ell, s2, nz):
        K = s2 * kern(Xi, Xi, ell) + nz * np.eye(len(Xi))
        Lc = np.linalg.cholesky(K + 1e-10 * np.eye(len(Xi)))
        alpha = np.linalg.solve(Lc.T, np.linalg.solve(Lc, r))
        return Lc, alpha

    try:
        it = 0
        while True:
            cfgs = [h[0] for h in oracle.history]
            Xi = np.stack([idx(c) for c in cfgs])
            y = np.array([h[1] for h in oracle.history])
            m = np.array([prior.predict(c) for c in cfgs])
            r = y - m
            s2 = max(float(np.var(r)), 1e-10)
            nz = 1e-3 * s2
            if it % 25 == 0:
                best_ll = -np.inf
                for ell in ells:
                    try:
                        Lc, al = fit(Xi, r, ell, s2, nz)
                    except np.linalg.LinAlgError:
                        continue
                    ll = -0.5 * r @ al - np.log(np.diag(Lc)).sum()
                    if ll > best_ll:
                        best_ll, state["ell"] = ll, ell
            Lc, al = fit(Xi, r, state["ell"], s2, nz)
            # candidates: budget-neutral neighbours of the 5 best + perturbed knapsack solutions
            top5 = np.argsort(y)[::-1][:5]
            cands, seen = [], set()
            for k in range(n_cand):
                if k < n_cand * 5 // 6:
                    c = bn_move(cfgs[top5[k % len(top5)]], oracle, w0, rng)
                else:
                    c = perturbed_mckp(w0, oracle, rng, 0.5)
                key = c.tobytes()
                if key not in oracle.cache and key not in seen:
                    seen.add(key)
                    cands.append(c)
            level = 1
            while not cands:
                c = fresh(w0, oracle, rng, min(level, 3))
                if c.tobytes() not in oracle.cache:
                    cands = [c]
                level += 1
            Ci = np.stack([idx(c) for c in cands])
            Ks = s2 * kern(Ci, Xi, state["ell"])
            mu = np.array([prior.predict(c) for c in cands]) + Ks @ al
            v = np.linalg.solve(Lc, Ks.T)
            sd = np.sqrt(np.clip(s2 - (v * v).sum(0), 1e-12, None))
            fbest = oracle.best_acc if np.isfinite(oracle.best_acc) else y.max()
            zz = (mu - fbest) / sd
            ei = (mu - fbest) * norm.cdf(zz) + sd * norm.pdf(zz)
            oracle(cands[int(np.argmax(ei))])
            it += 1
    except S.BudgetExhausted:
        pass


# ------------------------------------------------------------------------------------------ dispatcher
def run(method: str, oracle: S.Oracle, L: int, rng, seed: int, acc_top: float, delta: np.ndarray,
        fisher_omega: Optional[np.ndarray] = None) -> None:
    """Run a method handled by this module. Probes must already be preloaded if ``needs_probes``."""
    base, suf, kw = parse(method)
    if base == "abc_v2":
        if suf == "_fisher":  # no probes: Fisher-proxy prior, scale calibrated with two evaluations
            top_c = np.full(L, S.BITS[-1], dtype=np.int64)
            low_c = np.full(L, S.BITS[0], dtype=np.int64)
            a_top, a_low = oracle(top_c), oracle(low_c)
            om = _clean(np.asarray(fisher_omega, dtype=float) - np.asarray(fisher_omega)[:, -1:])
            om = np.clip(om, 0, None)
            scale = (a_top - a_low) / max(om[:, 0].sum(), 1e-12)
            S.run_abc_v2(oracle, L, rng, a_top, om * max(scale, 1e-12), **kw)
        else:
            S.run_abc_v2(oracle, L, rng, acc_top, delta, **kw)
    elif base == "ga_seed":
        run_ga_family(oracle, L, rng, acc_top, delta, **kw)
    elif base == "sa_ga":
        run_ga_family(oracle, L, rng, acc_top, delta, learn=True, screen_K=6, **kw)
    elif base == "ma_ga":
        run_ga_family(oracle, L, rng, acc_top, delta, ls_steps=5, **kw)
    elif base == "cmaes_seed":
        run_cmaes_seed(oracle, L, rng, seed, acc_top, delta)
    elif base == "itmckp":
        run_itmckp(oracle, L, rng, acc_top, delta, **kw)
    elif base == "bo_ts":
        run_bo_ts(oracle, L, rng, acc_top, delta)
    elif base == "bo_gp":
        run_bo_gp(oracle, L, rng, acc_top, delta)
    else:
        raise ValueError(method)


# ------------------------------------------------------------------------------------------ surrogate study
def surrogate_study(eval_fn: Callable[[np.ndarray], float], cost: np.ndarray, B: float, acc_top: float,
                    delta: np.ndarray, rng, n_train: int = 300, n_test: int = 300, n_pairs: int = 100) -> Dict:
    """Prediction accuracy of the additive surrogate and validity of its additive assumption.

    Configurations: half "structured" (perturbed MCKP solutions followed by 0-5 budget-neutral moves: the
    region ABC-Q searches), half "random" (uniform random, randomly repaired onto the budget).
    Models: probe-only additive prior; additive model refit by ridge-to-prior on the training set.
    Pairs: two layers both at the lowest bit-width (others at the top): measured joint drop vs. the sum of
    the two single-layer drops.
    """
    from scipy import stats
    L = delta.shape[0]
    orc = S.Oracle(eval_fn, cost, B, 10 ** 9)
    w0 = _clean(delta)

    def structured():
        c = perturbed_mckp(w0, orc, rng, float(rng.choice([0.25, 0.5, 1.0])))
        for _ in range(int(rng.randint(0, 6))):
            c = bn_move(c, orc, w0, rng)
        return c

    def random_cfg():
        return S.random_repair(rng.choice(S.BITS, size=L), orc, rng)

    def draw(n, seen):
        out = []
        while len(out) < n:
            c = structured() if len(out) % 2 == 0 else random_cfg()
            if c.tobytes() not in seen:
                seen.add(c.tobytes())
                out.append(c)
        return out

    seen: set = set()
    train = draw(n_train, seen)
    test = draw(n_test, seen)
    y_tr = np.array([orc(c) for c in train])
    y_te = np.array([orc(c) for c in test])
    kind = np.array(["structured" if k % 2 == 0 else "random" for k in range(len(test))])
    prior = S.AdditiveSurrogate(acc_top, w0, alpha=1.0)
    refit = S.AdditiveSurrogate(acc_top, w0, alpha=1.0)
    refit.fit(train, list(y_tr))
    res: Dict = {"n_train": n_train, "n_test": n_test}
    for name, model in (("probe_prior", prior), ("refit", refit)):
        p = np.array([model.predict(c) for c in test])
        for sub in ("all", "structured", "random"):
            msk = np.ones(len(test), bool) if sub == "all" else (kind == sub)
            yt, pp = y_te[msk], p[msk]
            res[f"{name}_{sub}_spearman"] = float(stats.spearmanr(pp, yt).correlation)
            res[f"{name}_{sub}_r2"] = float(1 - np.sum((yt - pp) ** 2) / np.sum((yt - yt.mean()) ** 2))
            res[f"{name}_{sub}_mae"] = float(np.mean(np.abs(yt - pp)))
    # additivity of pairwise damage at the lowest bit-width
    pairs = set()
    while len(pairs) < n_pairs:
        i, j = sorted(rng.choice(L, size=2, replace=False))
        pairs.add((int(i), int(j)))
    single, joint = [], []
    for i, j in pairs:
        c = np.full(L, S.BITS[-1], dtype=np.int64)
        c[i] = c[j] = S.BITS[0]
        joint.append(acc_top - orc(c))
        single.append(delta[i, 0] + delta[j, 0])
    single, joint = np.array(single), np.array(joint)
    slope = float(np.polyfit(single, joint, 1)[0])
    res.update({"pair_pearson": float(stats.pearsonr(single, joint)[0]), "pair_slope": slope,
                "pair_median_ratio": float(np.median(joint / np.clip(single, 1e-12, None))),
                "pair_frac_superadditive": float(np.mean(joint > single * 1.1)),
                "pairs_single": single.tolist(), "pairs_joint": joint.tolist(),
                "test_true": y_te.tolist(), "test_pred_prior": [prior.predict(c) for c in test],
                "test_pred_refit": [refit.predict(c) for c in test], "test_kind": kind.tolist(),
                "evals": orc.n})
    return res
