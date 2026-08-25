"""Trace recorder: mirrors interpreter execution, emitting SSA IR with
speculative guards plus a deoptimization-state snapshot at every guard."""
from .. import opcodes as O
from ..opcodes import OPNAMES
from ..values import truthy, VObject, VClosure, eq as val_eq
from ..errors import LangThrow, ExcWrap, RetWrap
from .ir import (SVal, TraceIR, AllocNode,
                 GUARD_INT, GUARD_NUM, GUARD_STR, GUARD_LIST,
                 GUARD_SHAPE, GUARD_TARGET, GUARD_RANGE, GUARD_NONZERO,
                 BINOP, LOADF, STOREF, ALLOC, CALLG, PRINTV, LENOF,
                 IDXGET, IDXSET, THROWV, MAKEFN, NOTV, NEGV, ISOP)

INLINE_MAX_OPS = 140
MAX_INLINE_DEPTH = 5
RECURSION_INLINE_DEPTH = 3
MAX_TRACE_INS = 900

_NA = object()


def classify_type(v):
    t = type(v)
    if t is int:
        return "int"
    if t is float:
        return "float"
    if t is str:
        return "str"
    if t is list:
        return "list"
    if t is VObject:
        return "obj"
    return "other"


class FrameEnv:
    __slots__ = ("codename", "closure_ref", "code", "locals", "stack",
                 "handlers", "pc", "call_pc")

    def __init__(self, codename, closure_ref, code):
        self.codename = codename
        self.closure_ref = closure_ref
        self.code = code
        self.locals = [None] * code.nlocals
        self.stack = []
        self.handlers = []
        self.pc = 0
        self.call_pc = -1


def find_active_finally(env):
    for h in reversed(env.handlers):
        if h["active"] and h["kind"] == "finally":
            return h
    return None


class Recorder:
    def __init__(self, ctrl, interp, kind, code, start_pc, entry_locals,
                 entry_stack, loop_id=-1, header_pc=-1):
        self.ctrl = ctrl
        self.interp = interp
        self.w = interp.w
        self.kind = kind
        self.trace = TraceIR()
        self.frames = []
        self.loop_id = loop_id
        self.header_pc = header_pc
        self.budget = MAX_TRACE_INS
        self.closed = None
        self.ret_val = None
        self.aid_counter = 0

        self.trace.metas = []
        f = FrameEnv(code.name, self._cref_for(code), code)
        f.pc = start_pc
        for i, v in enumerate(entry_locals):
            f.locals[i] = self.sv_arg(v)
        for v in entry_stack:
            f.stack.append(self.sv_arg(v))
        self.frames.append(f)
        self.meta_start = len(self.ctrl.metas)
        self._pending_evt = None
        # entry environment (for loop-close phi construction)
        self.entry_locals = list(f.locals)
        self.entry_stack = list(f.stack)

    # ---- value helpers ----
    def _cref_for(self, code):
        w = self.w
        if code.name in w.funcs:
            return ("global", code.name)
        for cn, kls in w.classes.items():
            for mn, mclosure in kls.methods.items():
                if mclosure.code is code:
                    return ("method", cn, mn)
        return ("global", code.name)

    def sv_const(self, v):
        s = SVal("const", const=v)
        s.rt = v
        return s

    def sv_arg(self, rtval):
        s = SVal("arg")
        s.rt = rtval
        return s

    GUARD_OPS = {"guard_int", "guard_num", "guard_str", "guard_list",
                 "guard_obj", "guard_shape", "guard_target", "guard_range",
                 "guard_nonzero", "guard_truthy"}

    def emit(self, op, args=(), aux=None, site=0, out=_NA, evname="",
             line=0, evpc=None):
        f = self.frames[-1]
        # delay the source-op event marker until after this bytecode's guards,
        # so a guard failure + interpreter redo does not duplicate the event.
        if self._pending_evt is not None and op not in self.GUARD_OPS:
            fname, pcx, opname, lnx = self._pending_evt
            self._pending_evt = None
            ev_ins = Ins_("evt", [], (fname, pcx, opname, lnx), 0, None,
                          fname, pcx, "", lnx)
            self.trace.ins.append(ev_ins)
            self.budget -= 1
        ins = Ins_(op, args, aux, site,
                   SVal("ins") if out is not _NA else None,
                   f.codename, evpc if evpc is not None else f.pc - 1,
                   evname, line)
        if ins.out is not None:
            ins.out.rt = out if out is not _NA else None
        self.trace.ins.append(ins)
        self.budget -= 1
        return ins

    def flush_evt(self):
        if self._pending_evt is not None:
            fname, pcx, opname, lnx = self._pending_evt
            self._pending_evt = None
            ev_ins = Ins_("evt", [], (fname, pcx, opname, lnx), 0, None,
                          fname, pcx, "", lnx)
            self.trace.ins.append(ev_ins)
            self.budget -= 1

    # ---- meta snapshotting ----
    def slot_of(self, sv):
        if sv is None:
            return ("c", None)
        if sv.kind == "const":
            return ("c", sv.const)
        if sv.kind == "alloc":
            return ("m", sv.aux.aid)
        return ("s", sv.vid)

    def snap_frames(self, top_pc_next):
        frames = []
        recs = {}
        n = len(self.frames)

        def slot_with_rec(sv):
            if sv is not None and sv.kind == "alloc":
                node = sv.aux
                recs.setdefault(node.aid, {
                    "cls": node.cls_name,
                    "keys": list(node.fields.keys()),
                    "fields": {f: self.slot_of(x)
                               for f, x in node.fields.items()},
                    "lid_vid": node.lid.vid,
                })
            return self.slot_of(sv)

        for i, env in enumerate(self.frames):
            pcn = top_pc_next if i == n - 1 else env.call_pc + 1
            fm = FrameMetaDraft(
                env.codename, env.closure_ref, pcn, env.code.nlocals,
                [slot_with_rec(v) for v in env.locals],
                [slot_with_rec(v) for v in env.stack],
                [(h["kind"], h["pc"], h["depth"], h["active"])
                 for h in env.handlers])
            frames.append(fm)
        return frames, recs



    def guard(self, op, args, key_kind, aux=None, site=0, pc_next=None):
        """Insert a guard. On failure, interpretation resumes at pc_next
        (default: current op, i.e., redo)."""
        cur = self.frames[-1]
        pn = cur.pc - 1 if pc_next is None else pc_next
        frames, recs = self.snap_frames(pn)
        meta = self.ctrl.new_meta(key_kind, frames, pn,
                                  self.trace_name_hint())
        meta._rec_drafts.update(recs)
        ins = self.emit(op, args, aux, site, out=_NA)
        ins.aux_guard_meta = meta
        return ins

    def trace_name_hint(self):
        return f"{self.kind}:{self.frames[0].codename}"

    def pre_meta(self, key_kind, pc=None):
        """Snapshot state BEFORE the current operation mutates the env, so
        the interpreter can redo the op generically after deopt."""
        cur = self.frames[-1]
        pcv = cur.pc - 1 if pc is None else pc
        frames, recs = self.snap_frames(pcv)
        meta = self.ctrl.new_meta(key_kind, frames, pcv,
                                  self.trace_name_hint())
        meta._rec_drafts.update(recs)
        return meta

    # ---- speculation planning ----
    def poisoned(self, key):
        return self.ctrl.policy.is_poisoned(tuple(key))

    def plan_binop(self, site, op):
        pairs = self.ctrl.fb_binop.get(site)
        if not pairs:
            return None
        kinds = set()
        for (x, y) in pairs:
            kinds.add(x)
            kinds.add(y)
        if op in ("==", "!="):
            return None
        if kinds == {"int"}:
            return "int"
        if kinds <= {"int", "float"}:
            return "num"
        if op == "+" and kinds == {"str"}:
            return "str"
        return None

    def plan_unop_minus(self, site):
        if self.poisoned("unop", site):
            return None
        pairs = self.ctrl.fb_binop.get(site)
        if not pairs:
            return None
        kinds = set()
        for (x, y) in pairs:
            kinds.update((x, y))
        return "num" if kinds <= {"int", "float"} else None

    def plan_shapes(self, site):
        s = self.ctrl.fb_shape.get(site)
        if not s:
            return []
        return sorted(s)[:2]

    def plan_container(self, site):
        s = self.ctrl.fb_idx.get(site)
        if not s or len(s) != 1:
            return None
        return next(iter(s))

    # ---- semantic steps ----
    def record(self):
        while True:
            if self.budget <= 0:
                cur = self.frames[-1]
                self.terminate_deopt("budget", cur.pc)
                return self.trace
            f = self.frames[-1]
            pc = f.pc
            op, a, b, ln = f.code[pc]
            f.pc += 1
            stop = self.step(f, op, a, b, ln, pc)
            if stop:
                return self.trace

    def step(self, f, op, a, b, ln, pc):
        st = f.stack
        loc = f.locals
        self._pending_evt = (f.codename, pc, OPNAMES[op], ln)
        if op == O.CONST:
            st.append(self.sv_const(a))
            self.flush_evt()
        elif op == O.LOADL:
            st.append(loc[a])
            self.flush_evt()
        elif op == O.STOREL:
            loc[a] = st.pop()
            self.flush_evt()
        elif op == O.BINOP:
            pre = self.pre_meta(("binop", f.codename, pc))
            r = st.pop()
            l = st.pop()
            st.append(self.binop(l, r, a, b, pc, ln, pre))
        elif op == O.UNOP:
            v = st.pop()
            if a == "not":
                pre0 = self.pre_meta(("unop", f.codename, pc))
                ins = self.emit(NOTV, [v], out=(not truthy(v.rt)))
                st.append(ins.out)
            else:
                spec = None if self.poisoned(("unop", f.codename, pc)) \
                    else self.plan_binop(b, "-")
                if spec in ("int", "num"):
                    g = GUARD_INT if spec == "int" else GUARD_NUM
                    pre = self.pre_meta(("unop", f.codename, pc))
                    gi = self.emit(g, [v], out=_NA)
                    gi.aux_guard_meta = pre
                    ins = self.emit(NEGV, [v], out=-v.rt, evname="UNOP",
                                    line=ln)
                else:
                    ins = self.emit_generic_1("neg", v, b, ln, "UNOP", pre)
                st.append(ins.out)
        elif op == O.JMP:
            self.flush_evt()
            f.pc = a
        elif op in (O.JF, O.JT):
            v = st.pop()
            t = truthy(v.rt)
            jump_taken = (not t) if op == O.JF else t
            # continuing path follows the observed direction; the deopt exit
            # resumes on the OTHER path.
            exit_pc = f.pc if jump_taken else a
            if jump_taken:
                f.pc = a
            # Branch guards do not redo the JF/JT on failure (the condition
            # is consumed on both paths, so the op event is flushed before
            # the guard.
            self.flush_evt()
            # observed truthiness along the continuing path
            obs_t = (not jump_taken) if op == O.JF else jump_taken
            fr, rc = self.snap_frames(exit_pc)
            meta = self.ctrl.new_meta(("branch", f.codename, pc),
                                      fr, exit_pc,
                                      self.trace_name_hint())
            meta._rec_drafts.update(rc)
            ins = self.emit("guard_truthy", [v], aux=obs_t, out=_NA)
            ins.aux_guard_meta = meta
        elif op == O.CALL:
            pre = self.pre_meta(("call", f.codename, pc))
            n = a
            clos_s = st.pop()
            argv = st[len(st) - n:] if n else []
            if n:
                del st[len(st) - n:]
            self.do_call(clos_s, argv, b, pc, ln, pre)
        elif op == O.MCALL:
            argc, meth = a
            pre = self.pre_meta(("mcall", f.codename, pc))
            recv = st[len(st) - 1 - argc]
            rrt = recv.rt
            if type(rrt) is not VObject:
                raise LangThrow("TypeError: method call on non-object")
            m = rrt.shape.cls.methods.get(meth)
            if m is None:
                raise LangThrow(f"AttributeError: "
                                f"{rrt.shape.cls.name}.{meth}")
            args = st[len(st) - argc:] if argc else []
            if argc:
                del st[len(st) - argc:]
            st.pop()
            self.do_mcall(recv, meth, m, args, b, pc, ln, pre)
        elif op == O.RET:
            v = st.pop()
            if len(self.frames) > 1:
                self.frames.pop()
                self.frames[-1].stack.append(v)
            else:
                hv = find_active_finally(f)
                if hv is not None:
                    del st[hv["depth"]:]
                    hv["active"] = False
                    st.append(self.sv_const(RetWrap(v.rt)))
                    f.pc = hv["pc"]
                else:
                    self.ret_val = v
                    self.closed = "ret"
                    self.trace.ret_sv = v
                    return True
        elif op == O.ALLOC:
            cls_name = a
            lid = self.w.next_lid()
            kls = self.w.classes[cls_name]
            real = VObject([], kls.root_shape, lid)
            aid = self.aid_counter
            self.aid_counter += 1
            lid_sv = SVal("lid")
            lid_sv.rt = lid
            node = AllocNode(aid, cls_name, lid_sv, b)
            sv = SVal("alloc")
            sv.aux = node
            sv.rt = real
            self.trace.allocs[aid] = node
            ins = self.emit(ALLOC, [], aux=(cls_name, aid), site=b,
                            out=real, evname="ALLOC", line=ln)
            ins.out_lid = lid_sv
            st.append(sv)
        elif op == O.GETATTR:
            pre = self.pre_meta(("getattr", f.codename, pc))
            o = st.pop()
            st.append(self.getattr_(o, a, b, pc, ln, pre))
        elif op == O.SETATTR:
            pre = self.pre_meta(("setattr", f.codename, pc))
            v = st.pop()
            o = st.pop()
            self.setattr_(o, a, v, b, pc, ln, pre)
        elif op == O.IDXGET:
            pre = self.pre_meta(("idxget", f.codename, pc))
            i = st.pop()
            o = st.pop()
            cont = None if self.poisoned(("idxget", f.codename, pc)) \
                else self.plan_container(b)
            if cont in ("list", "str"):
                g = GUARD_LIST if cont == "list" else GUARD_STR
                gi = self.emit(g, [o], out=_NA); gi.aux_guard_meta = pre
                gr = self.emit(GUARD_RANGE, [i, o], out=_NA)
                gr.aux_guard_meta = pre
                ins = self.emit(IDXGET, [o, i], out=o.rt[i.rt], evname="IDXGET",
                                line=ln)
            else:
                ins = self.emit_generic(("idxget",), [o, i], b)
                ins.aux_raise_meta = pre
            st.append(ins.out)
        elif op == O.IDXSET:
            pre = self.pre_meta(("idxset", f.codename, pc))
            v = st.pop()
            i = st.pop()
            o = st.pop()
            pc_key = ("idxset", f.codename, pc)
            if not self.poisoned(pc_key) and \
                    self.plan_container(b) == "list":
                gi = self.emit(GUARD_LIST, [o], out=_NA); gi.aux_guard_meta = pre
                gr = self.emit(GUARD_RANGE, [i, o], out=_NA)
                gr.aux_guard_meta = pre
                self.emit(IDXSET, [o, i, v], out=_NA, evname="IDXSET", line=ln)
                o.rt[i.rt] = v.rt
            else:
                gi2 = self.emit_generic(("idxset",), [o, i, v], b)
                gi2.aux_raise_meta = pre
        elif op == O.LIST:
            n = a
            items = st[len(st) - n:] if n else []
            if n:
                del st[len(st) - n:]
            rt = [x.rt for x in items]
            ins = self.emit("list", items, aux=n, out=rt, evname="LIST",
                            line=ln)
            st.append(ins.out)
        elif op == O.LEN:
            pre = self.pre_meta(("len", f.codename, pc))
            v = st.pop()
            tv = type(v.rt)
            pk = ("len", f.codename, pc)
            if tv is list and not self.poisoned(pk):
                gi = self.emit(GUARD_LIST, [v], out=_NA); gi.aux_guard_meta = pre
                ins = self.emit(LENOF, [v], out=len(v.rt), evname="LEN",
                                line=ln)
            elif tv is str and not self.poisoned(pk):
                gi = self.emit(GUARD_STR, [v], out=_NA); gi.aux_guard_meta = pre
                ins = self.emit(LENOF, [v], out=len(v.rt))
            else:
                ins = self.emit_generic(("len",), [v], b)
                ins.aux_raise_meta = pre
            st.append(ins.out)
        elif op == O.PRINT:
            v = st.pop()
            self.emit(PRINTV, [v], out=_NA)
            self.interp.do_print(v.rt)
            st.append(self.sv_const(None))
        elif op == O.THROW:
            v = st.pop()
            self.interp.ev_throw(v.rt)
            tfr, trc = self.snap_frames(pc + 1)
            meta = self.ctrl.new_meta(("throw", f.codename, pc),
                                      tfr, pc + 1,
                                      self.trace_name_hint())
            meta._rec_drafts.update(trc)
            self.emit(THROWV, [v], out=_NA, evname="THROW", line=ln)
            self.trace.exit_raise_meta = meta
            self.closed = "raise"
            return True
        elif op == O.TRYPUSH:
            f.handlers.append({"kind": a[0], "pc": a[1],
                               "depth": len(st), "active": True})
            self.emit("trypush", [], aux=(a[0], a[1]), out=_NA,
                      evname="TRYPUSH", line=ln)
        elif op == O.TRYPOP:
            for h in reversed(f.handlers):
                if h["active"]:
                    h["active"] = False
                    break
            self.emit("trypop", [], out=_NA, evname="TRYPOP", line=ln)
        elif op == O.ENDFINALLY:
            st_top = st[-1].rt if st else None
            if type(st_top) is RetWrap:
                st.pop()
                v = st_top.value
                hv = find_active_finally(f)
                if hv is not None:
                    del st[hv["depth"]:]
                    hv["active"] = False
                    st.append(self.sv_const(RetWrap(v)))
                    f.pc = hv["pc"]
                else:
                    self.ret_val = self.sv_const(v)
                    self.closed = "ret"
                    return True
            elif type(st_top) is ExcWrap:
                # unreachable while tracing; bail out safely
                self.terminate_deopt("endfinally", pc)
                return True
            else:
                self.emit("endfinally", [], out=_NA, evname="ENDFINALLY",
                          line=ln)
        elif op == O.FN:
            pnames, subcode = f.code.const_fns[a]
            caps = tuple(loc[i].rt for i in b)
            caps_s = [loc[i] for i in b]
            real = VClosure(subcode, caps, subcode.name)
            ins = self.emit(MAKEFN, caps_s, aux=subcode, out=real,
                            evname="FN", line=ln)
            st.append(ins.out)
        elif op == O.IS:
            r = st.pop()
            l = st.pop()
            tl = type(l.rt)
            if tl is VObject or tl is VClosure or tl is list:
                res = l.rt is r.rt
            else:
                res = val_eq(l.rt, r.rt)
            ins = self.emit(ISOP, [l, r], out=res, evname="IS", line=ln)
            st.append(ins.out)
        elif op == O.BACKEDGE:
            if (self.kind == "osr" and a == self.loop_id
                    and len(self.frames) == 1):
                if self.close_loop(pc):
                    return True
                self.terminate_deopt("loopmismatch", pc + 1)
                return True
            self.terminate_deopt("backedge", pc + 1)
            return True
        elif op == O.NOP:
            self.flush_evt()
        elif op == O.LOADG:
            wv = self.w
            if a in wv.vars:
                rt = wv.vars[a]
            elif a in wv.funcs:
                rt = wv.global_closure(a)
            elif a in wv.classes:
                rt = wv.classes[a]
            else:
                raise LangThrow(f"NameError: unknown global {a}")
            ins = self.emit("loadg", [], aux=a, out=rt)
            st.append(ins.out)
        elif op == O.STOREG:
            vsv = st.pop()
            self.w.vars[a] = vsv.rt
            self.emit("storeg", [vsv], aux=a, out=_NA)
        else:
            raise RuntimeError(f"recorder: bad opcode {op}")
        self.flush_evt()
        return False

    # ---- operations ----
    def binop(self, l, r, op, site, pc, ln, pre=None):
        codename = self.frames[-1].codename
        spec = None if self.poisoned(("binop", codename, pc)) \
            else self.plan_binop(site, op)
        if spec is not None:
            g = GUARD_INT if spec == "int" else GUARD_NUM
            key = ("binop", self.frames[-1].codename, pc)
            for x in (l, r):
                ins = self.emit(g, [x], out=_NA)
                ins.aux_guard_meta = pre
            if op in ("/", "%"):
                ins = self.emit(GUARD_NONZERO, [r], out=_NA)
                ins.aux_guard_meta = pre
            rt = compute_binop(l.rt, r.rt, op)
            ins = self.emit(BINOP, [l, r], aux=op, site=site, out=rt)
            return ins.out
        g_ins = self.emit_generic(("binop", op), [l, r], site)
        g_ins.aux_raise_meta = pre
        return g_ins.out

    def getattr_(self, o, name, site, pc, ln, pre=None):
        if o.kind == "alloc":
            node = o.aux
            fv = node.fields.get(name)
            if fv is None:
                raise LangThrow(f"AttributeError: no field {name} "
                                f"on {node.cls_name}")
            self.emit(LOADF, [o], aux=name, site=site, out=fv.rt,
                      evname="GETATTR", line=ln)
            return fv
        sids = self.plan_shapes(site)
        if len(sids) == 1:
            shape = self.w.shapes.by_key_shape(sids[0])
            gi = self.emit(GUARD_SHAPE, [o],
                           aux=(sids[0], shape.cls.method_version), out=_NA)
            gi.aux_guard_meta = pre
            ins = self.emit(LOADF, [o],
                            aux=("off", shape.index[name], name), site=site,
                            out=o.rt.slots[shape.index[name]])
            return ins.out
        if len(sids) == 2 and name in \
                self.w.shapes.by_key_shape(sids[0]).index and \
                name in self.w.shapes.by_key_shape(sids[1]).index:
            offs = [self.w.shapes.by_key_shape(s).index[name] for s in sids]
            mvs = [self.w.shapes.by_key_shape(s).cls.method_version
                   for s in sids]
            ins = self.emit("loadf_poly", [o], aux=(tuple(sids), name, offs,
                                                    tuple(mvs)),
                            site=site, out=o.rt.slots[offs[0]],
                            evname="GETATTR", line=ln)
            ins.aux_guard_meta = pre
            return ins.out
        gi = self.emit_generic(("getattr", name), [o], site)
        gi.aux_raise_meta = pre
        return gi.out

    def setattr_(self, o, name, v, site, pc, ln, pre=None):
        if o.kind == "alloc":
            node = o.aux
            node.fields[name] = v
            self.emit(STOREF, [o, v], aux=name, site=site, out=_NA,
                      evname="SETATTR", line=ln)
            return
        sids = [] if self.poisoned(("setattr", self.frames[-1].codename, pc)) \
            else self.plan_shapes(site)
        if len(sids) == 1:
            shape = self.w.shapes.by_key_shape(sids[0])
            idx = shape.index.get(name)
            if idx is not None:
                gi = self.emit(GUARD_SHAPE, [o],
                               aux=(sids[0], shape.cls.method_version),
                               out=_NA)
                gi.aux_guard_meta = pre
                self.emit(STOREF, [o, v], aux=("off", idx, name), site=site,
                          out=_NA, evname="SETATTR", line=ln)
                o.rt.slots[idx] = v.rt
                self.interp.ev_setf(site, o.rt.lid, name, v.rt)
                return
        gi = self.emit_generic(("setattr", name), [o, v], site)
        gi.aux_raise_meta = pre

    def do_call(self, clos_s, argv, site, pc, ln, pre=None):
        callee = clos_s.rt
        if type(callee) is not VClosure:
            raise LangThrow("TypeError: call of non-function")
        name = callee.code.name
        if not self.ctrl.policy.is_blacklisted(name):
            gi = self.emit(GUARD_TARGET, [clos_s], aux=callee, out=_NA)
            gi.aux_guard_meta = pre
            same = sum(1 for env in self.frames
                       if env.codename == name)
            if (len(callee.code) <= INLINE_MAX_OPS
                    and len(self.frames) < MAX_INLINE_DEPTH
                    and same < RECURSION_INLINE_DEPTH):
                self.inline_into(callee, argv, pc)
                return
        res = self.exec_generic_call(callee, [x.rt for x in argv])
        ins = self.emit(CALLG, [clos_s] + argv, aux="plain", site=site,
                        out=res)
        ins.aux_raise_meta = pre
        self.frames[-1].stack.append(ins.out)

    def do_mcall(self, recv, meth, m, args, site, pc, ln, pre=None):
        rrt = recv.rt
        if recv.kind != "alloc" and not self.poisoned(
                ("mcall", self.frames[-1].codename, pc)):
            sids = sorted(self.ctrl.fb_mcall.get(site, set()))
            if rrt.shape.sid in sids[:2]:
                gi = self.emit(GUARD_SHAPE, [recv],
                               aux=(rrt.shape.sid,
                                    rrt.shape.cls.method_version),
                               out=_NA)
                gi.aux_guard_meta = pre
                msame = sum(1 for env in self.frames
                            if env.codename == m.code.name)
                if len(m.code) <= INLINE_MAX_OPS and \
                        len(self.frames) < MAX_INLINE_DEPTH and \
                        msame < RECURSION_INLINE_DEPTH:
                    self.inline_into(m, [recv] + args, pc)
                    return
                res = self.exec_generic_call(m, [recv.rt] +
                                             [x.rt for x in args])
                ins = self.emit(CALLG, [recv] + args, aux=("meth", meth),
                                site=site, out=res)
                ins.aux_raise_meta = pre
                self.frames[-1].stack.append(ins.out)
                return
        res = self.exec_generic_call(m, [recv.rt] + [x.rt for x in args])
        ins = self.emit(CALLG, [recv] + args, aux=("methdyn", meth),
                        site=site, out=res)
        ins.aux_raise_meta = pre
        self.frames[-1].stack.append(ins.out)

    def inline_into(self, callee, argvals, call_pc):
        caller = self.frames[-1]
        caller.call_pc = call_pc
        env = FrameEnv(callee.code.name, ("obj", callee), callee.code)
        for i, pidx in enumerate(callee.code.params[:callee.code.nargs]):
            env.locals[pidx] = argvals[i]
        caps = callee.captures
        if caps:
            base = len(callee.code.params) - len(caps)
            for j, cv in enumerate(caps):
                env.locals[callee.code.params[base + j]] = \
                    self.sv_const(cv)
        self.frames.append(env)
        self.budget -= 0

    def exec_generic_call(self, callee, args):
        return self.interp.exec_sub(callee, args)

    def emit_generic(self, auxkey, args, site):
        """Generic (unspeculated) operation executed by the runtime helper."""
        rt = None
        k = auxkey[0]
        if k == "binop":
            rt = self.interp.binop(args[0].rt, args[1].rt, auxkey[1])
        elif k == "getattr":
            rt = self.interp.generic_getattr(args[0].rt, auxkey[1])
        elif k == "setattr":
            self.interp.generic_setattr(args[0].rt, auxkey[1],
                                        args[1].rt, site)
            rt = _NA
        elif k == "idxget":
            rt = self.interp.index_get(args[0].rt, args[1].rt)
        elif k == "idxset":
            self.interp.index_set(args[0].rt, args[1].rt, args[2].rt)
            rt = _NA
        elif k == "len":
            rt = self.interp.generic_len(args[0].rt)
        ins = self.emit("generic", args, aux=auxkey, site=site,
                        out=rt)
        return ins

    def emit_generic_1(self, op, v, site, ln, evname, pre=None):
        ins = self.emit("generic", [v], aux=("neg",), site=site,
                        out=(-v.rt if type(v.rt) in (int, float) else None))
        return ins

    # ---- termination ----
    def terminate_deopt(self, reason, pc):
        dfr, drc = self.snap_frames(pc)
        meta = self.ctrl.new_meta(("exit", reason, self.frames[-1].codename,
                                   pc),
                                  dfr, pc,
                                  self.trace_name_hint())
        meta._rec_drafts.update(drc)
        self.emit("deopt_exit", [], aux=(reason,), out=_NA)
        self.trace.exit_deopt_meta = meta
        self.closed = "deopt"

    def emit_terminate_deopt(self, reason, pc):
        self.terminate_deopt(reason, pc)

    def emit_terminate_ret(self, v):
        self.ret_val = v
        self.closed = "ret"

    # ---- loop close ----
    def close_loop(self, backedge_pc):
        f = self.frames[-1]
        if len(f.stack) != len(self.entry_stack):
            return False
        phis = {}
        for i, (e, c) in enumerate(zip(self.entry_locals, f.locals)):
            if e is not c:
                phis[("l", i)] = (e, c)
        for i, (e, c) in enumerate(zip(self.entry_stack, f.stack)):
            if e is not c:
                phis[("s", i)] = (e, c)
        new_phis = {}
        for k, (e, c) in phis.items():
            p = SVal("phi", entry=e, back=c)
            p.rt = c.rt
            new_phis[k] = p
            if k[0] == "l":
                f.locals[k[1]] = p
            else:
                f.stack[k[1]] = p
        # rewrite uses of entry values in recorded body
        replace_map = {}
        for k, p in new_phis.items():
            e = p.entry
            if e.kind != "phi":
                replace_map[id(e)] = p
        for ins in self.trace.ins:
            for j, av in enumerate(ins.args):
                np = replace_map.get(id(av))
                if np is not None:
                    ins.args[j] = np
            if getattr(ins, "out_lid", None) is not None:
                np = replace_map.get(id(ins.out_lid))
                if np is not None:
                    ins.out_lid = np
        self.trace.phis = list(new_phis.values())
        self.trace.loop = True
        # metas snapshotted before loop-close reference entry values that are
        # now phis: retarget those slots so mid-loop deopts see live values.
        vid_phi = {}
        for p in new_phis.values():
            if p.entry.kind != "phi":
                vid_phi[p.entry.vid] = p

        def conv_slot(slot):
            if slot[0] == "s" and slot[1] in vid_phi:
                return ("s", vid_phi[slot[1]].vid)
            return slot

        for meta in self.ctrl.metas[self.meta_start:]:
            for fm in meta.frames:
                fm.locals = [conv_slot(x) for x in fm.locals]
                fm.stack = [conv_slot(x) for x in fm.stack]
            for draft in meta._rec_drafts.values():
                draft["fields"] = {f: conv_slot(x)
                                   for f, x in draft["fields"].items()}
        bfr, brc = self.snap_frames(backedge_pc)
        bem = self.ctrl.new_meta(
            ("backedge", f.codename, self.header_pc),
            bfr, backedge_pc,
            self.trace_name_hint())
        bem._rec_drafts.update(brc)
        self.trace.exit_backedge_meta = bem
        # the closing JMP bytecode is never executed by the recorder; emit a
        # synthetic event marker so optimized iterations produce the same
        # event stream as the interpreter.
        jmp_pc = backedge_pc + 1
        if jmp_pc < len(f.code) and f.code[jmp_pc][0] == O.JMP:
            self.emit("evt", [], aux=(f.codename, jmp_pc, "JMP",
                                      f.code[jmp_pc][3]), out=_NA)
        self.emit("loopback", [], aux=new_phis, out=_NA)
        self.closed = "loop"
        return True


# ---- small local classes/helpers ----
class Ins_(object):
    __slots__ = ("op", "args", "aux", "site", "out", "fname", "pc", "opname",
                 "line", "aux_guard_meta", "out_lid", "aux_raise_meta")

    def __init__(self, op, args, aux, site, out, fname, pc, opname, line):
        self.op = op
        self.args = list(args)
        self.aux = aux
        self.site = site
        self.out = out
        self.fname = fname
        self.pc = pc
        self.opname = opname
        self.line = line
        self.aux_guard_meta = None
        self.out_lid = None
        self.aux_raise_meta = None


class FrameMetaDraft:
    __slots__ = ("codename", "closure_ref", "pc_next", "nlocals", "locals",
                 "stack", "handlers")

    def __init__(self, codename, closure_ref, pc_next, nlocals, locals_,
                 stack, handlers):
        self.codename = codename
        self.closure_ref = closure_ref
        self.pc_next = pc_next
        self.nlocals = nlocals
        self.locals = locals_
        self.stack = stack
        self.handlers = handlers


def compute_binop(l, r, op):
    from ..values import is_num
    if op == "+":
        return l + r
    if op == "-":
        return l - r
    if op == "*":
        return l * r
    if op == "/":
        return l / r
    if op == "%":
        return l % r
    if op == "<":
        return l < r
    if op == "<=":
        return l <= r
    if op == ">":
        return l > r
    if op == ">=":
        return l >= r
    raise RuntimeError(op)


GENERIC_RT = {
    "getattr": lambda rec, args, key: rec.interp.generic_getattr(
        args[0].rt, key[1]),
    "setattr": lambda rec, args, key: rec.interp.generic_setattr(
        args[0].rt, key[1], args[1].rt, 0),
    "binop": lambda rec, args, key: rec.interp.binop(
        args[0].rt, args[1].rt, key[1]),
    "idxget": lambda rec, args, key: rec.interp.index_get(
        args[0].rt, args[1].rt),
    "idxset": lambda rec, args, key: rec.interp.index_set(
        args[0].rt, args[1].rt, args[2].rt),
    "len": lambda rec, args, key: rec.interp.generic_len(args[0].rt),
}
