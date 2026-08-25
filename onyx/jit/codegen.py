"""Code generation: finalize deopt metadata, emit a specialized Python
function per trace, compile with exec()."""
from .ir import (ALLOC, LOADF, STOREF, CALLG, BINOP, NOTV, NEGV, ISOP,
                 PRINTV, LENOF, IDXGET, IDXSET, THROWV, MAKEFN,
                 GUARD_INT, GUARD_NUM, GUARD_STR, GUARD_LIST, GUARD_SHAPE,
                 GUARD_TARGET, GUARD_RANGE, GUARD_NONZERO)

BINOP_PY = {"+": "+", "-": "-", "*": "*", "/": "/", "%": "%",
            "<": "<", "<=": "<=", ">": ">", ">=": ">="}


def lit(v):
    if v is None or v is True or v is False:
        return repr(v)
    if isinstance(v, (int, float, str)):
        return repr(v)
    raise RuntimeError(f"non-literal const {v!r}")


def finalize_metas(trace, alloc_map):
    """Convert symbolic slots into register-name slots; build rec tables."""
    repl = getattr(trace, "meta_repl", {}) or {}
    vid_map = getattr(trace, "vid_map", {}) or {}

    def resolve_reg(vid):
        seen = set()
        while vid in repl and vid not in seen:
            seen.add(vid)
            vid = repl[vid]
        return vid_map.get(vid) or alloc_map.get("v%d" % vid)

    from .deopt import DeoptFrameMeta

    for meta in trace.metas:
        # first pass: materialization records
        recs = {}
        for aid, draft in meta._rec_drafts.items():
            lid_reg = resolve_reg(draft["lid_vid"])
            fields = {}
            for f, slot in draft["fields"].items():
                fields[f] = conv_slot(slot, lid_reg, aid, recs, resolve_reg)
            recs[aid] = {"cls": draft["cls"], "lid_reg": lid_reg,
                         "keys": draft["keys"], "fields": fields}
        new_frames = []
        for fm in meta.frames:
            locs = [conv_slot(s, None, None, recs, resolve_reg)
                    for s in fm.locals]
            stk = [conv_slot(s, None, None, recs, resolve_reg)
                   for s in fm.stack]
            new_frames.append(DeoptFrameMeta(
                fm.codename, fm.closure_ref, fm.pc_next, fm.nlocals,
                locs, stk, fm.handlers))
        meta.frames = new_frames
        meta.recs = recs
    return trace.metas


def conv_slot(s, _lid, _aid, recs, resolve_reg):
    tag = s[0]
    if tag == "c":
        return ("c", s[1])
    if tag == "s":
        r = resolve_reg(s[1])
        return ("r", r) if r else ("c", None)
    return ("m", s[1])


def payload_regs(meta):
    regs = set()

    def walk(slot):
        if slot[0] == "r":
            regs.add(slot[1])
        elif slot[0] == "m":
            rec = meta.recs[slot[1]]
            regs.add(rec["lid_reg"])
            for fs in rec["fields"].values():
                walk(fs)

    for fm in meta.frames:
        for s in fm.locals:
            walk(s)
        for s in fm.stack:
            walk(s)
    return sorted(r for r in regs if r)


def pay_literal(meta):
    regs = payload_regs(meta)
    return "{" + ", ".join(f"{r!r}: {r}" for r in regs) + "}"


def generate(ctrl, trace, entry_vals, name):
    g = GenGlobals()
    L = []

    def e1(s=""):
        L.append("    " + s)

    def e2(s=""):
        L.append("        " + s)

    def e3(s=""):
        L.append("            " + s)

    alloc_map = trace.alloc_map
    vid_map = getattr(trace, "vid_map", {})
    _extra = [0]

    # ensure every live entry value has a register
    for sv in entry_vals:
        if sv is None or sv.kind == "const":
            continue
        if id(sv) not in alloc_map:
            nm = f"e{_extra[0]}"
            _extra[0] += 1
            alloc_map[id(sv)] = nm
            vid_map[sv.vid] = nm

    def R(sv):
        if sv is None:
            return "None"
        if sv.kind == "const":
            return lit(sv.const)
        return alloc_map[id(sv)]

    finalize_metas(trace, alloc_map)

    args = [sv for sv in entry_vals if sv.kind != "const"]
    sig = ", ".join(f"a{i}" for i in range(len(args)))
    L.append(f"def {name}(E{', ' + sig if sig else ''}):")
    ai = 0
    for sv in entry_vals:
        if sv.kind == "const":
            continue
        e1(f"{R(sv)} = a{ai}")
        ai += 1
    e1("M = -1")
    CAP = ctrl.trace_iter_cap
    if trace.loop:
        e1(f"ep = {ctrl.w.epoch}")
        e1("cnt = 0")

    if trace.loop:
        lb_i = next(i for i, x in enumerate(trace.ins) if x.op == "loopback")
        phis = trace.ins[lb_i].aux
        for k, p in phis.items():
            e1(f"{R(p)} = {R(p.entry)}")

    e1("try:")

    body_start = 0
    if trace.loop:
        while body_start < len(trace.ins) and trace.ins[body_start].op in (
                GUARD_SHAPE, LOADF):
            body_start += 1
    else:
        body_start = 0

    def gen_guard_line(em, bad_cond, meta):
        pay = pay_literal(meta)
        key_lit = repr(tuple(meta.key))
        em(f"if {bad_cond} or (E.force_key is not None and "
           f"E.force_key == {key_lit}):")
        em(f"    return ('d', {meta.mid}, {pay})")

    def gen_ins(ins, em):
        op = ins.op
        if op == "evt":
            fname, pc, opname, ln = ins.aux
            em(f"if E.EV: E.ev('op', {fname!r}, {pc}, {opname!r})")
            return
        if op == "setf_evt":
            site, fname = ins.aux
            em(f"if E.EV: E.ev('setf', {site}, {R(ins.args[0])}, "
               f"{fname!r}, E.vr({R(ins.args[1])}))")
            return
        if op.startswith("nop_") or op == "evt_like":
            return
        if op in ("trypush", "trypop", "endfinally"):
            return
        m = getattr(ins, "aux_guard_meta", None)
        if op == GUARD_INT:
            gen_guard_line(em, f"type({R(ins.args[0])}) is not int", m)
        elif op == GUARD_NUM:
            r = R(ins.args[0])
            gen_guard_line(em,
                           f"type({r}) is not int and type({r}) is not float",
                           m)
        elif op == GUARD_STR:
            gen_guard_line(em, f"type({R(ins.args[0])}) is not str", m)
        elif op == GUARD_LIST:
            r = R(ins.args[0])
            gen_guard_line(em, f"type({r}) is not list and "
                               f"type({r}) is not VArray", m)
        elif op == "guard_truthy":
            t = "True" if ins.aux else "False"
            gen_guard_line(em, f"bool({R(ins.args[0])}) != {t}", m)
        elif op == GUARD_SHAPE:
            sid, mv = ins.aux
            r = R(ins.args[0])
            gen_guard_line(em, f"{r}.shape.sid != {sid} or "
                               f"{r}.shape.cls.method_version != {mv}", m)
        elif op == GUARD_TARGET:
            gn = g.add(ins.aux)
            gen_guard_line(em, f"{R(ins.args[0])} is not {gn}", m)
        elif op == GUARD_RANGE:
            gen_guard_line(
                em,
                f"not (0 <= {R(ins.args[0])} < len({R(ins.args[1])}))", m)
        elif op == GUARD_NONZERO:
            gen_guard_line(em, f"{R(ins.args[0])} == 0", m)
        elif op == "loadf_poly":
            sids, fname, offs, mvs = ins.aux
            r = R(ins.args[0])
            meta = m
            pay = pay_literal(meta)
            key_lit = repr(tuple(meta.key))
            conds = []
            for k, sid in enumerate(sids):
                shp = g.add(ctrl.w.shapes.by_key_shape(sid))
                conds.append((f"{r}.shape is {shp} and "
                              f"{r}.shape.cls.method_version == {mvs[k]}",
                              offs[k]))
            em("_s_ok = False")
            em("_o_off = 0")
            for c, off in conds:
                em(f"if not _s_ok and ({c}):")
                em(f"    _o_off = {off}")
                em("    _s_ok = True")
            em(f"if not _s_ok:")
            em(f"    if not (E.force_key is not None and "
               f"E.force_key == {key_lit}):")
            em(f"        return ('d', {meta.mid}, {pay})")
            em(f"    _o_off = {offs[0]}")
            em(f"{R(ins.out)} = {r}.slots[_o_off]")
        elif op == BINOP:
            o = BINOP_PY[ins.aux]
            em(f"{R(ins.out)} = {R(ins.args[0])} {o} {R(ins.args[1])}")
        elif op == NOTV:
            em(f"{R(ins.out)} = not {R(ins.args[0])}")
        elif op == NEGV:
            em(f"{R(ins.out)} = -{R(ins.args[0])}")
        elif op == ISOP:
            em(f"{R(ins.out)} = E.is_({R(ins.args[0])}, {R(ins.args[1])})")
        elif op == LOADF:
            _, off, fname = ins.aux
            ro = R(ins.args[0])
            em(f"{R(ins.out)} = {ro}.slots[{off}]")
        elif op == STOREF:
            _, off, fname = ins.aux
            ro = R(ins.args[0])
            rv = R(ins.args[1])
            em(f"{ro}.slots[{off}] = {rv}")
            em(f"if E.EV: E.ev('setf', {ins.site}, {ro}.lid, "
               f"{fname!r}, E.vr({rv}))")
        elif op == ALLOC:
            cls_name, aid = ins.aux
            node = trace.allocs[aid]
            rlid = R(node.lid)
            em(f"{rlid} = E.next_lid()")
            em(f"if E.EV: E.ev('alloc', {ins.site}, {rlid}, {cls_name!r})")
            if node.escaped:
                rs = g.add(ctrl.root_shape(cls_name))
                em(f"{R(ins.out)} = VObject([], {rs}, {rlid})")
        elif op == CALLG:
            aux = ins.aux
            mid = ins.aux_raise_meta.mid
            em(f"M = {mid}")
            ctrl.metas[mid].raise_used = True
            if aux == "plain":
                rc = R(ins.args[0])
                rargs = ", ".join(R(a) for a in ins.args[1:])
                em(f"{R(ins.out)} = E.call_any({rc}, [{rargs}])")
            else:
                kind, meth = aux
                recv = R(ins.args[0])
                rargs = ", ".join(R(a) for a in ins.args[1:])
                fn = "E.mcall_fast" if kind == "meth" else "E.mcall_any"
                em(f"{R(ins.out)} = {fn}({recv}, {meth!r}, [{rargs}])")
        elif op == "generic":
            aux = ins.aux
            rm = getattr(ins, "aux_raise_meta", None)
            kind = aux[0]
            if kind == "binop":
                em(f"M = {rm.mid}")
                ctrl.metas[rm.mid].raise_used = True
                em(f"{R(ins.out)} = E.binop({R(ins.args[0])}, "
                   f"{R(ins.args[1])}, {aux[1]!r})")
            elif kind == "getattr":
                em(f"{R(ins.out)} = E.getattr_g({R(ins.args[0])}, "
                   f"{aux[1]!r})")
            elif kind == "setattr":
                em(f"E.setattr_g({R(ins.args[0])}, {aux[1]!r}, "
                   f"{R(ins.args[1])}, {ins.site})")
            elif kind == "idxget":
                em(f"M = {rm.mid}")
                ctrl.metas[rm.mid].raise_used = True
                em(f"{R(ins.out)} = E.idxget({R(ins.args[0])}, "
                   f"{R(ins.args[1])})")
            elif kind == "idxset":
                em(f"M = {rm.mid}")
                ctrl.metas[rm.mid].raise_used = True
                em(f"E.idxset({R(ins.args[0])}, {R(ins.args[1])}, "
                   f"{R(ins.args[2])})")
            elif kind == "len":
                em(f"{R(ins.out)} = E.lenof({R(ins.args[0])})")
            elif kind == "neg":
                em(f"{R(ins.out)} = -{R(ins.args[0])}")
            else:
                raise RuntimeError(f"generic kind {kind}")
        elif op == PRINTV:
            em(f"E.do_print({R(ins.args[0])})")
        elif op == LENOF:
            em(f"{R(ins.out)} = len({R(ins.args[0])})")
        elif op == IDXGET:
            em(f"{R(ins.out)} = {R(ins.args[0])}[{R(ins.args[1])}]")
        elif op == IDXSET:
            em(f"{R(ins.args[0])}[{R(ins.args[1])}] = {R(ins.args[2])}")
        elif op == "loadg":
            em(f"{R(ins.out)} = E.loadg({ins.aux!r})")
        elif op == "storeg":
            em(f"E.storeg({ins.aux!r}, {R(ins.args[0])})")
        elif op == "list":
            items = ", ".join(R(a) for a in ins.args)
            em(f"{R(ins.out)} = [{items}]")
        elif op == THROWV:
            rv = R(ins.args[0])
            em(f"if E.EV: E.ev_throw({rv})")
            mid = trace.exit_raise_meta.mid
            em(f"M = {mid}")
            ctrl.metas[mid].raise_used = True
            em(f"raise _LT({rv})")
        elif op == MAKEFN:
            code = ins.aux
            gn = g.add((code, code.name))
            caps = ", ".join(R(a) for a in ins.args)
            em(f"{R(ins.out)} = E.make_fn({gn}, ({caps},))")
        elif op == "deopt_exit":
            meta = trace.exit_deopt_meta
            em(f"return ('d', {meta.mid}, {pay_literal(meta)})")
        elif op == "loopback":
            phis = ins.aux
            bem = trace.exit_backedge_meta
            em("cnt += 1")
            em(f"if cnt >= {CAP} or ep != E.epoch:")
            e4pay = pay_literal(bem)
            em(f"    return ('d', {bem.mid}, {e4pay})")
            for kk, p in phis.items():
                em(f"{R(p)} = {R(p.back)}")
            em("continue")
        else:
            raise RuntimeError(f"codegen: unknown op {op}")

    if trace.loop:
        for i in range(body_start):
            gen_ins(trace.ins[i], e2)
        e2("while True:")
        for i in range(body_start, len(trace.ins)):
            gen_ins(trace.ins[i], e3)
    else:
        for i in range(len(trace.ins)):
            gen_ins(trace.ins[i], e2)
        if trace.closed == "ret":
            em = e2
            em(f"return ('ok', {R(trace.ret_sv)})")

    e1("except _LT as _ex:")
    e2("if M == -1: raise")
    emitted = set()
    for meta in trace.metas:
        if getattr(meta, "raise_used", False) and meta.mid not in emitted:
            emitted.add(meta.mid)
            e2(f"if M == {meta.mid}:")
            e2(f"    return ('raise', {meta.mid}, {pay_literal(meta)}, "
               f"_ex.value)")
    e2("raise")

    src = "\n".join(L)
    gd = {
        "VObject": ctrl.VObject,
        "VArray": ctrl.VArray,
        "_LT": ctrl.LangThrow,
        "E": ctrl,
    }
    gd.update(g.d)
    exec(compile(src, f"<jit:{name}>", "exec"), gd)
    return gd[name], src


class GenGlobals:
    def __init__(self):
        self.d = {}
        self.n = 0

    def add(self, obj):
        name = f"_g{self.n}"
        self.n += 1
        self.d[name] = obj
        return name
