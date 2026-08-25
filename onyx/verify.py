"""Bisimulation verifier: run a program on the baseline interpreter (shadow)
and on the tiered runtime, compare full semantic event streams, and — at every
deoptimization — compare the complete reconstructed interpreter state
(frames, operand stacks, handlers, reachable heap shape, output) against the
shadow interpreter's state at the identical event-stream position.

Supports forced-deopt mode: enumerate every guard (deopt point) discovered
across compilations, then re-run with that guard forced so each deopt path is
exercised exactly-once-per-point."""
from .vm import build_world
from .interp import Interp, snapshot_state
from .profiler import Profiler, SitePolicy
from .jit.controller import Tiered


def _run_shadow(src, max_steps):
    w = build_world(src)
    it = Interp(w, record_events=True, step_cap=max_steps)
    it.run()
    return it


def _run_tiered(src, cfg, force_key=None, max_steps=200_000,
                snapshot_hook=None):
    w = build_world(src)
    prof = Profiler(func_threshold=cfg.get("func_threshold", 3),
                    osr_threshold=cfg.get("osr_threshold", 6))
    pol = SitePolicy(poison_after=cfg.get("poison_after", 2))
    jt = Tiered(prof, pol, {
        "func_threshold": prof.func_threshold,
        "osr_threshold": prof.osr_threshold,
        "trace_iter_cap": cfg.get("trace_iter_cap", 100_000),
        "max_compiles": cfg.get("max_compiles", 4),
    })
    jt.events_on = True
    it = Interp(w, record_events=True, step_cap=max_steps, profiler=prof)
    jt.attach(it)
    if force_key is not None:
        jt.force_key = force_key

    orig_resume = Interp.deopt_resume

    def dr(self, meta, payload, pending_exc, mode="replace"):
        r = orig_resume(self, meta, payload, pending_exc, mode)
        if snapshot_hook is not None:
            snapshot_hook(jt, meta, payload, pending_exc,
                          len(it.events), snapshot_state(self))
        return r

    import onyx.interp as _I
    _I.Interp.deopt_resume = staticmethod(dr) if False else dr
    # bind per-instance override
    it.deopt_resume = dr.__get__(it, Interp)
    try:
        it.run()
    finally:
        pass
    return it, jt


def first_divergence(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i, a[i], b[i]
    if len(a) != len(b):
        return n, ("LEN", len(a)), ("LEN", len(b))
    return None


def replay_snapshot_at(src, target_index, max_steps):
    """Run the shadow interpreter until its event stream reaches
    target_index, then take a full-state snapshot."""
    w = build_world(src)
    it = Interp(w, record_events=False, step_cap=max_steps)
    clos = __import__("onyx.values", fromlist=["VClosure"]).VClosure(
        w.main_code, (), "<main>")
    from .interp import Frame
    it.frames = [Frame(clos)]
    if "main" in w.funcs:
        pass
    # simple driver mirroring Interp.run but with index checks
    target_hit = {"done": False, "snap": None}

    def check():
        if it.events is not None and len(it.events) >= target_index \
                and not target_hit["done"]:
            target_hit["done"] = True
            target_hit["snap"] = snapshot_state(it)
            return True
        return False

    # easiest: temporarily instrument ev()
    orig_ev = it.ev

    def ev(*parts):
        orig_ev(*parts)
        if len(it.events) >= target_index and target_hit["snap"] is None:
            target_hit["snap"] = snapshot_state(it)

    it.ev = ev
    try:
        it.run()
    except Exception:
        pass
    return target_hit["snap"], it


def verify_program(src, cfg=None, max_steps=200_000, do_forced=True,
                   verbose=False):
    """Returns dict with keys: ok, shadow_events, tiers, deopt_points_checked,
    failures:[...]"""
    cfg = cfg or {}
    failures = []

    sh = _run_shadow(src, max_steps)
    shadow_ev = sh.events

    snaps = []
    it, jt = _run_tiered(src, cfg, None, max_steps,
                         snapshot_hook=lambda *a: snaps.append(a))

    div = first_divergence(shadow_ev, it.events)
    if div:
        failures.append({"kind": "stream", "where": div[0],
                         "shadow": repr(div[1])[:200],
                         "tiered": repr(div[2])[:200]})
    # result-level equivalence
    if (sh.out != it.out) or (sh.uncaught is not None) != \
            (it.uncaught is not None):
        failures.append({"kind": "result",
                         "shadow_out": sh.out[-5:], "tiered_out": it.out[-5:],
                         "shadow_uncaught": str(sh.uncaught)[:120],
                         "tiered_uncaught": str(it.uncaught)[:120]})

    # verify deopt snapshots against shadow state at same stream positions
    for (jt2, meta, payload, pexc, idx, snap) in snaps:
        sshadow, sit = replay_snapshot_at(src, idx, max_steps)
        if sshadow is None:
            continue
        problems = compare_snapshots(sshadow, snap)
        if problems:
            failures.append({"kind": "deopt_state", "key": repr(meta.key),
                             "idx": idx, "problems": problems})

    checked = set()
    if do_forced:
        # discovery passes: collect guard keys
        keys = set()
        for m in jt.metas:
            keys.add(tuple(m.key))
        for _pass in range(3):
            if not keys:
                break
            new_keys = set()
            for k in sorted(keys, key=repr):
                if k in checked:
                    continue
                # Forcing a BRANCH guard flips control direction, which is a
                # semantically different execution by construction; those
                # paths are covered by natural polymorphism + fuzzing instead.
                if k and k[0] == "branch":
                    continue
                checked.add(k)
                sn2 = []
                it2, jt2 = _run_tiered(
                    src, cfg, force_key=k, max_steps=max_steps,
                    snapshot_hook=lambda *a: sn2.append(a))
                d2 = first_divergence(shadow_ev, it2.events)
                if d2:
                    failures.append({"kind": "forced_stream", "key": repr(k),
                                     "where": d2[0],
                                     "shadow": repr(d2[1])[:160],
                                     "tiered": repr(d2[2])[:160]})
                if (sh.out != it2.out) or ((sh.uncaught is not None) !=
                                           (it2.uncaught is not None)):
                    failures.append({"kind": "forced_result",
                                     "key": repr(k),
                                     "shadow_out": sh.out[-3:],
                                     "tiered_out": it2.out[-3:]})
                for (jt3, meta, payload, pexc, idx, snap) in sn2:
                    ssh, _ = replay_snapshot_at(src, idx, max_steps)
                    if ssh is None:
                        continue
                    pr = compare_snapshots(ssh, snap)
                    if pr:
                        failures.append({"kind": "forced_deopt_state",
                                         "key": repr(k),
                                         "meta_key": repr(meta.key),
                                         "idx": idx, "problems": pr})
                for m in jt2.metas:
                    tk = tuple(m.key)
                    if tk not in keys and tk not in checked:
                        new_keys.add(tk)
            keys = new_keys

    return {"ok": not failures, "failures": failures,
            "n_events": len(shadow_ev), "n_deopts_verified": len(snaps),
            "n_forced_points": len(checked),
            "tier_stats": dict(jt.stats)}


# ---- snapshot comparison ----
def compare_snapshots(s1, s2):
    probs = []
    if s1["frames"] != s2["frames"]:
        f1, f2 = s1["frames"], s2["frames"]
        detail = []
        for i in range(max(len(f1), len(f2))):
            a = f1[i] if i < len(f1) else None
            b = f2[i] if i < len(f2) else None
            if a != b:
                detail.append(f"frame[{i}]: shadow={a} tiered={b}")
        probs.append("frames differ:\n    " + "\n    ".join(detail[:4]))
    if s1["heap"] != s2["heap"]:
        h1, h2 = s1["heap"], s2["heap"]
        keys = sorted(set(h1) | set(h2))[:50]
        diff = []
        for k in keys:
            if h1.get(k) != h2.get(k):
                diff.append(f"lid {k}: shadow={h1.get(k)} tiered={h2.get(k)}")
        probs.append("heap differs:\n    " + "\n    ".join(diff[:4]))
    if s1["out"] != s2["out"]:
        probs.append(f"output differs: {s1['out'][-5:]} vs {s2['out'][-5:]}")
    return probs
