"""Tiering controller: decides when to compile, owns the trace cache,
deopt-meta registry, speculation policy, and the runtime helpers used by
generated traces (the `E` object)."""
from ..values import VObject, VArray, VClosure, truthy, eq as val_eq
from ..errors import LangThrow
from ..interp import vrepr, _NO_TRACE
from ..opcodes import JMP
from .recorder import Recorder
from . import optimize as opt
from .regalloc import allocate
from .valcheck import check_mapped
from .codegen import generate


class CompiledTrace:
    __slots__ = ("key", "kind", "fn", "src", "entry_vals", "trace",
                 "ncompile", "n_enter", "n_deopt")

    def __init__(self, key, kind, fn, src, entry_vals, trace):
        self.key = key
        self.kind = kind
        self.fn = fn
        self.src = src
        self.entry_vals = entry_vals
        self.trace = trace
        self.ncompile = 1
        self.n_enter = 0
        self.n_deopt = 0


class Tiered:
    def __init__(self, profiler, policy, config=None):
        cfg = config or {}
        self.prof = profiler
        self.policy = policy
        self.w = None
        self.interp = None
        self.func_threshold = cfg.get("func_threshold", 40)
        self.osr_threshold = cfg.get("osr_threshold", 200)
        self.trace_iter_cap = cfg.get("trace_iter_cap", 2_000_000)
        self.max_compiles_per_key = cfg.get("max_compiles", 3)
        self.events_on = False
        self.force_key = None
        self.recording = False
        self.running = 0          # >0 while a compiled trace is executing
        self.metas = []
        self.traces = {}
        self.compile_counts = {}
        # feedback tables (written by the interpreter loop via self.fb view)
        fb = {"binop": {}, "shape": {}, "mcall": {}, "call": {}, "idx": {}}
        self.fb = fb
        self.fb_binop = fb["binop"]
        self.fb_shape = fb["shape"]
        self.fb_mcall = fb["mcall"]
        self.fb_call = fb["call"]
        self.fb_idx = fb["idx"]
        # exported names for generated code
        self.VObject = VObject
        self.VArray = VArray
        self.LangThrow = LangThrow
        self.stats = {"compiles": 0, "deopts": 0, "forced": 0,
                      "spills": 0, "hoists": 0}

    # ---- attach ----
    def attach(self, interp):
        self.interp = interp
        self.w = interp.w
        interp.jit = self
        interp.fb = self.fb

    def root_shape(self, cls_name):
        return self.w.classes[cls_name].root_shape

    # ---- meta creation (called by the recorder) ----
    def new_meta(self, key, draft_frames, top_pc_next, hint):
        from .deopt import DeoptMeta
        meta = DeoptMeta(len(self.metas), tuple(key), draft_frames,
                         self.w.epoch, hint)
        self.metas.append(meta)
        return meta

    # ---- interpreter hooks ----
    def maybe_enter_call(self, interp, f, ln, callee, argv, site,
                         recv=None, meth=None):
        if self.recording or self.running:
            return _NO_TRACE
        name = callee.code.name
        if self.policy.is_blacklisted(name):
            return _NO_TRACE
        if not self.prof.hot_func(name):
            return _NO_TRACE
        entry_rt = list(argv) + list(callee.captures)
        ct = self.get_trace(("func", name), entry_rt=entry_rt,
                            osr_ctx=callee.code)
        if ct is None:
            return _NO_TRACE
        res = self.run_trace(ct, entry_rt)
        ct.n_enter += 1
        if res[0] == "ok":
            return ("ok", res[1])
        if res[0] == "d":
            ct.n_deopt += 1
            self.stats["deopts"] += 1
            self.note_deopt(res[1])
            interp.deopt_resume(self.metas[res[1]], res[2],
                                pending_exc=None, mode="push")
            return ("consumed",)
        raise RuntimeError(f"bad trace result {res[0]}")

    def maybe_osr(self, interp, f, loop_id, site, ln):
        if self.recording:
            return
        name = f.code.name
        if self.policy.is_blacklisted(name):
            return
        if not self.prof.hot_loop(name, loop_id):
            return
        key = ("osr", name, loop_id)
        ct = self.get_trace(key, osr_ctx=(f, loop_id),
                            entry_rt=list(f.locals) + list(f.stack))
        if ct is None:
            return
        # Entering the trace takes over control at the loop header, which
        # skips the interpreter's closing JMP bytecode; emit its event so the
        # semantic stream stays aligned with the shadow engine.
        if self.events_on and f.pc < len(f.code) and f.code[f.pc][0] == JMP:
            self.interp.ev("op", f.code.name, f.pc, "JMP")
        res = self.run_trace(ct, list(f.locals) + list(f.stack))
        ct.n_enter += 1
        if res[0] == "d":
            ct.n_deopt += 1
            self.stats["deopts"] += 1
            self.note_deopt(res[1])
            interp.deopt_resume(self.metas[res[1]], res[2],
                                pending_exc=None, mode="replace")

    def note_deopt(self, mid):
        meta = self.metas[mid]
        fname = meta.frames[0].codename if meta.frames else "?"
        self.policy.note_failure(meta.key, func_name=fname)

    # ---- compilation ----
    def get_trace(self, key, osr_ctx=None, entry_rt=None):
        ct = self.traces.get(key)
        if ct is not None:
            return ct
        n = self.compile_counts.get(key, 0)
        if n >= self.max_compiles_per_key:
            return None
        self.compile_counts[key] = n + 1
        ct = self.compile(key, osr_ctx, entry_rt)
        if ct is None:
            return None
        self.traces[key] = ct
        return ct

    def compile(self, key, osr_ctx=None, entry_rt=None):
        kind = key[0]
        m0 = len(self.metas)
        try:
            if kind == "func":
                code = osr_ctx if hasattr(osr_ctx, "nargs") else \
                    self.lookup_code(key[1])
                nargs = code.nargs
                init_locals = [None] * code.nlocals
                k = 0
                for pidx in code.params[:nargs]:
                    init_locals[pidx] = entry_rt[k]; k += 1
                for pidx in code.params[nargs:]:
                    init_locals[pidx] = entry_rt[k]; k += 1
                rec = Recorder(self, self.interp, "func", code, 0,
                               init_locals, [], -1, -1)
                entry_vals = [rec.frames[0].locals[i]
                              for i in range(code.nargs)]
                # captured closure variables follow the declared params
                entry_vals += [rec.frames[0].locals[i]
                               for i in code.params[nargs:]]
            else:  # osr
                f, loop_id = osr_ctx
                head_pc = self.loop_header(f, f.pc - 1)
                rec = Recorder(self, self.interp, "osr", f.code, head_pc,
                               list(f.locals), list(f.stack),
                               loop_id, head_pc)
                entry_vals = list(rec.frames[0].locals) + \
                    list(rec.frames[0].stack)
        except LangThrow:
            del self.metas[m0:]
            return None
        self.recording = True
        try:
            trace = rec.record()
            trace.closed = rec.closed
        except LangThrow:
            del self.metas[m0:]
            return None
        finally:
            self.recording = False
        if trace.closed not in ("loop", "ret"):
            del self.metas[m0:]
            return None
        # metas created during recording belong to this trace
        trace.ret_sv = rec.ret_val if trace.closed == "ret" else None
        trace.entry_vals = entry_vals
        trace.metas = self.metas[m0:]
        for meta in trace.metas:
            meta.trace_ref = trace
        # optimizations
        esc = opt.scalar_replace(trace)
        n_hoist = opt.licm(trace)
        self.stats["hoists"] += n_hoist
        alloc_map, vid_map, spills = allocate(trace)
        trace.alloc_map = alloc_map
        trace.vid_map = vid_map
        if not check_mapped(trace, alloc_map):
            del self.metas[m0:]
            return None
        self.stats["spills"] += spills
        opt.dce(trace)
        name = f"tr_{kind}_{len(self.traces)}"
        fn, src = generate(self, trace, entry_vals, name)
        self.stats["compiles"] += 1
        ct = CompiledTrace(key, kind, fn, src, entry_vals, trace)
        return ct

    def lookup_code(self, codename):
        w = self.w
        if codename in w.funcs:
            return w.funcs[codename]
        for cn, kls in w.classes.items():
            for mn, mclosure in kls.methods.items():
                if mclosure.code.name == codename or mn == codename:
                    return mclosure.code
        raise KeyError(codename)

    @staticmethod
    def loop_header(f, backedge_pc):
        op, a, b, ln = f.code[backedge_pc]
        if op == 8:      # JMP
            return a
        op2, a2, _b2, _l2 = f.code[backedge_pc + 1]
        return a2 if op2 == 8 else backedge_pc

    # ---- trace execution ----
    def run_trace(self, ct, vals):
        self.running += 1
        try:
            return ct.fn(self, *vals)
        finally:
            self.running -= 1

    # ---- helpers used by generated code (the `E` object) ----
    def next_lid(self):
        return self.w.next_lid()

    @property
    def EV(self):
        return self.events_on

    @property
    def epoch(self):
        return self.w.epoch

    def ev(self, *parts):
        self.interp.events.append(parts)

    def vr(self, v):
        return vrepr(v)

    def do_print(self, v):
        self.interp.do_print(v)

    def ev_throw(self, v):
        if self.events_on:
            self.interp.ev("throw", vrepr(v))

    def is_(self, a, b):
        t = type(a)
        if t is VObject or t is VArray or t is VClosure:
            return a is b
        return val_eq(a, b)

    def make_fn(self, pair, caps):
        code, nm = pair
        return VClosure(code, tuple(caps), nm)

    def binop(self, l, r, op):
        return self.interp.binop(l, r, op)

    def getattr_g(self, o, name):
        return self.interp.generic_getattr(o, name)

    def setattr_g(self, o, name, v, site):
        self.interp.generic_setattr(o, name, v, site)

    def idxget(self, o, i):
        return self.interp.index_get(o, i)

    def idxset(self, o, i, v):
        self.interp.index_set(o, i, v)

    def lenof(self, o):
        return self.interp.generic_len(o)

    def loadg(self, name):
        w = self.w
        if name in w.vars:
            return w.vars[name]
        if name in w.funcs:
            return w.global_closure(name)
        if name in w.classes:
            return w.classes[name]
        raise LangThrow(f"NameError: unknown global {name}")

    def storeg(self, name, v):
        self.w.vars[name] = v

    def call_any(self, clos, args):
        return self.interp.exec_sub(clos, args)

    def mcall_fast(self, recv, meth, args):
        m = recv.shape.cls.methods.get(meth)
        if m is None:
            raise LangThrow(f"AttributeError: {recv.shape.cls.name}.{meth}")
        return self.interp.exec_sub(m, [recv] + args)

    def mcall_any(self, recv, meth, args):
        if type(recv) is not VObject:
            raise LangThrow("TypeError: method call on non-object")
        m = recv.shape.cls.methods.get(meth)
        if m is None:
            raise LangThrow(f"AttributeError: {recv.shape.cls.name}.{meth}")
        return self.interp.exec_sub(m, [recv] + args)



