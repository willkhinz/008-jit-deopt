"""Trace-level optimizations: escape analysis / scalar replacement,
LICM (hoisting invariant shape guards + loads out of pure loops), DCE."""
from .ir import LOADF, STOREF, ALLOC, CALLG, IDXSET, THROWV

# ops with effects on the heap or control that block LICM
SIDE_EFFECT_OPS = {"generic", CALLG, STOREF, IDXSET, THROWV, "storeg",
                   "guard_truthy", MAKEFN_ if False else "makefn_placeholder"}


def analyze_escapes(trace):
    """Mark AllocNodes whose object value escapes the trace."""
    escaped = set()

    def use(v):
        if v is not None and v.kind == "alloc":
            escaped.add(v.aux.aid)

    for ins in trace.ins:
        for a in ins.args:
            use(a)
        if ins.op == "loopback":
            for p in ins.aux.values():
                use(p.entry)
                use(p.back)
        # values captured into deopt metas as ('s', vid) still need a real
        # register but NOT a real object: materialization handles those.
    return escaped


def scalar_replace(trace):
    """Rewrite virtual field accesses on non-escaping allocations.
    Returns set of escaped aids."""
    escaped = analyze_escapes(trace)
    for node in trace.allocs.values():
        node.escaped = node.aid in escaped

    repl = {}      # id(old SVal) -> replacement SVal
    vid_repl = {}  # old vid -> new vid (for deopt meta slots)
    new_ins = []
    from .ir import SVal
    nil_cache = {}

    def nil_sv():
        c = nil_cache.get(0)
        if c is None:
            c = SVal("const", const=None)
            c.rt = None
            nil_cache[0] = c
        return c

    for ins in trace.ins:
        if ins.op == LOADF and ins.args and ins.args[0].kind == "alloc" \
                and ins.args[0].aux.escaped:
            ins.op = "generic"
            ins.aux = ("getattr", ins.aux)
            new_ins.append(ins)
            continue
        if ins.op == STOREF and ins.args and ins.args[0].kind == "alloc" \
                and ins.args[0].aux.escaped:
            name = ins.aux if isinstance(ins.aux, str) else ins.aux[2]
            ins.op = "generic"
            ins.aux = ("setattr", name)
            new_ins.append(ins)
            continue
        if ins.op == LOADF and ins.args and ins.args[0].kind == "alloc" \
                and not ins.args[0].aux.escaped:
            node = ins.args[0].aux
            fv = node.fields.get(ins.aux)
            if fv is None:
                fv = nil_sv()
                node.fields[ins.aux] = fv
            repl[id(ins.out)] = fv
            vid_repl[ins.out.vid] = fv.vid
            ins.op = "evt_like"          # keep only for event parity
            ins.out = None
            new_ins.append(ins)
            continue
        if ins.op == STOREF and ins.args[0].kind == "alloc" \
                and not ins.args[0].aux.escaped:
            node = ins.args[0].aux
            node.fields[ins.aux] = ins.args[1]
            # keep a pure event marker so the semantic stream still sees the
            # field write (the object itself is never materialized here)
            ins.op = "setf_evt"
            ins.args = [node.lid, ins.args[1]]
            ins.aux = (ins.site, ins.aux)
            ins.out = None
            new_ins.append(ins)
            continue
        if ins.op == STOREF and ins.args[0].kind == "alloc" \
                and ins.args[0].aux.escaped:
            name = ins.aux if isinstance(ins.aux, str) else ins.aux[2]
            ins.op = "generic"
            ins.aux = ("setattr", name)
            new_ins.append(ins)
            continue
        new_ins.append(ins)

    # apply loadf forwarding everywhere (including later ins and metas)
    if repl:
        for lst in (trace.ins, new_ins):
            for ins in lst:
                for j, a in enumerate(ins.args):
                    r = repl.get(id(a))
                    if r is not None:
                        ins.args[j] = r
                ol = getattr(ins, "out_lid", None)
                if ol is not None:
                    pass
                if ins.op == "loopback":
                    new_aux = {}
                    for k2, p2 in ins.aux.items():
                        e2_, b2 = p2.entry, p2.back
                        r2 = repl.get(id(e2_))
                        if r2 is not None and e2_.kind != "phi":
                            e2_ = r2
                        r3 = repl.get(id(b2))
                        if r3 is not None and b2.kind != "phi":
                            b2 = r3
                        from .ir import SVal as _S
                        np2 = _S("phi", entry=e2_, back=b2)
                        np2.rt = b2.rt
                        new_aux[k2] = np2
                    ins.aux = new_aux
        trace.meta_repl = vid_repl
    else:
        trace.meta_repl = {}
    trace.ins = new_ins
    return escaped


def collect_meta_vids(trace):
    vids = set()
    for meta in getattr(trace, "metas", ()):
        for fm in meta.frames:
            for slot in list(fm.locals) + list(fm.stack):
                if slot[0] == "s":
                    vids.add(slot[1])
            for (_k, _p, _d, _a) in fm.handlers:
                pass
        for rec in getattr(meta, "_rec_drafts", {}).values():
            vids.add(rec["lid_vid"])
            for s in rec["fields"].values():
                if s[0] == "s":
                    vids.add(s[1])
    trace.meta_vids = vids


def dce(trace):
    """Remove pure instructions whose results are unused."""
    collect_meta_vids(trace)
    for _ in range(3):
        used = set()
        if getattr(trace, "ret_sv", None) is not None:
            used.add(id(trace.ret_sv))
        for ins in trace.ins:
            for a in ins.args:
                if a is not None:
                    used.add(id(a))
            if getattr(ins, "out_lid", None) is not None:
                used.add(id(ins.out_lid))
            if ins.op == "loopback":
                for p in ins.aux.values():
                    used.add(id(p.back))
                    used.add(id(p.entry))
        used.update(trace.meta_vids)
        kept = []
        for ins in trace.ins:
            if ins.op in ("nop_loadf_virtual", "nop_storef_virtual", ALLOC,
                          "loopback", "deopt_exit", "throwv"):
                kept.append(ins)
                continue
            if ins.out is not None and id(ins.out) not in used:
                if ins.aux_guard_meta is not None or \
                        getattr(ins, "aux_raise_meta", None) is not None:
                    kept.append(ins)
                    continue
                if ins.op in ("generic", CALLG) or \
                        ins.op.startswith("trypop") or \
                        ins.op.startswith("tryPu"):
                    kept.append(ins)
                    continue
                if ins.opname:      # event-bearing op marker
                    kept.append(ins)
                    continue
                continue
            kept.append(ins)
        if len(kept) == len(trace.ins):
            break
        trace.ins = kept


def licm(trace):
    """Hoist invariant guard_shape+loadf pairs out of side-effect-free loop
    bodies. Returns count hoisted."""
    if not trace.loop:
        return 0
    lb_idx = None
    for i, ins in enumerate(trace.ins):
        if ins.op == "loopback":
            lb_idx = i
            break
    if lb_idx is None:
        return 0
    body = trace.ins[:lb_idx]
    for ins in body:
        if ins.op in ("generic", CALLG, STOREF, IDXSET, THROWV, "storeg",
                      "trypush", "trypop", "endfinally", ALLOC,
                      "loadf_poly"):
            return 0
        if ins.op == "evt_like":
            return 0     # virtual field traffic implies object mutation risk
    entry_ids = {id(sv) for sv in getattr(trace, "entry_vals", ())}
    hoisted, rest, n = [], [], 0
    i = 0
    while i < len(body):
        ins = body[i]
        if ins.op == "guard_shape" and id(ins.args[0]) in entry_ids:
            nxt = body[i + 1] if i + 1 < len(body) else None
            if nxt is not None and nxt.op == LOADF and \
                    nxt.args and nxt.args[0] is ins.args[0]:
                hoisted.append(ins)
                hoisted.append(nxt)
                i += 2
            else:
                hoisted.append(ins)
                i += 1
            n += 1
            continue
        rest.append(ins)
        i += 1
    if n:
        trace.ins = hoisted + rest + trace.ins[lb_idx:]
    return n
