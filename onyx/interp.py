"""The Onyx interpreter: baseline VM and shadow/reference engine.

Uses an explicit frame stack (not Python recursion) so that deoptimization can
rebuild/replace arbitrary frame chains. Emits optional semantic event streams
and full-state snapshots used by the bisimulation verifier.
"""
from . import opcodes as O
from .errors import LangThrow, ExcWrap, RetWrap, LimitExceeded
from .values import (VObject, VArray, VClosure, Klass, Shape, truthy, eq,
                     fmt, is_num)

MAX_DEPTH = 200


class Frame:
    __slots__ = ("clos", "code", "pc", "locals", "stack", "handlers")

    def __init__(self, clos, args=None):
        self.clos = clos
        self.code = clos.code
        self.pc = 0
        self.locals = [None] * self.code.nlocals
        if args:
            for i in range(min(len(args), self.code.nargs)):
                self.locals[self.code.params[i]] = args[i]
        if clos.captures:
            base = len(self.code.params) - len(clos.captures)
            for j, cv in enumerate(clos.captures):
                self.locals[base + j] = cv
        self.stack = []
        self.handlers = []      # dicts: {kind,pc,depth,active}

    def snapshot_meta(self):
        return (self.code.name, self.pc,
                [(h["kind"], h["pc"], h["depth"], h["active"])
                 for h in self.handlers])


class ShapeTable:
    def __init__(self):
        self.by_key = {}
        self.next_sid = 1
        self.by_sid = {}

    def by_key_shape(self, sid):
        return self.by_sid[sid]

    def root(self, klass):
        s = self.by_key.get((klass.name, ()))
        if s is None:
            s = Shape(self.next_sid, klass, ())
            self.next_sid += 1
            self.by_key[(klass.name, ())] = s
            self.by_sid[s.sid] = s
            klass.root_shape = s
        return s

    def get_shape(self, klass, keys):
        s = self.by_key.get((klass.name, keys))
        if s is None:
            s = Shape(self.next_sid, klass, keys)
            self.next_sid += 1
            self.by_key[(klass.name, keys)] = s
            self.by_sid[s.sid] = s
        return s


class World:
    """Globals: functions, classes, variables."""

    def __init__(self):
        self.funcs = {}          # name -> Code
        self.classes = {}        # name -> Klass
        self.vars = {}
        self.shapes = ShapeTable()
        self.lid_counter = 0
        self.epoch = 0

    def next_lid(self):
        self.lid_counter += 1
        return self.lid_counter

    def bump_epoch(self):
        self.epoch += 1

    def load(self, funcs, classes, main_code):
        self.funcs.update(funcs)
        self.main_code = main_code
        for cname, methods in classes:
            k = self.classes.setdefault(cname, Klass(cname))
            self.shapes.root(k)
        for cname, methods in classes:
            k = self.classes[cname]
            for mname, mcode in methods:
                k.methods[mname] = VClosure(mcode, (), mcode.name)

    def global_closure(self, name, cache={}):
        c = cache.get(name)
        if c is None or c.code is not self.funcs[name]:
            c = VClosure(self.funcs[name], (), name)
            cache[name] = c
        return c


def vrepr(v):
    t = type(v)
    if v is None:
        return ("nil",)
    if t is bool:
        return ("b", v)
    if t is int:
        return ("i", v)
    if t is float:
        return ("f", v)
    if t is str:
        return ("s", v)
    if t is list:
        return ("arr0", tuple(vrepr(x) for x in v))
    if t is VArray:
        return ("arr", v.lid, tuple(vrepr(x) for x in v.items))
    if t is VObject:
        return ("obj", v.lid)
    if t is VClosure:
        return ("fn", v.name)
    return ("?", str(v))


_NO_TRACE = object()


class Interp:
    def __init__(self, world, record_events=False, step_cap=50_000_000,
                 profiler=None):
        self.w = world
        self.out = []
        self.events = [] if record_events else None
        self.step_cap = step_cap
        self.steps = 0
        self.frames = []
        self.uncaught = None       # (value, tb) if program aborted
        self.result = None
        self.profiler = profiler
        self.jit = None            # set by tiering controller
        self.trace_depth = 0       # guard against trace-in-trace recursion
        self._floor = 0
        self._sub = False
        self.fb = None             # speculation feedback (dict of dicts)

    # ---- events ----
    def ev(self, *parts):
        self.events.append(parts)

    # ---- entry ----
    def run(self, max_steps=None):
        cap = max_steps or self.step_cap
        if self.w.main_code is not None:
            clos = VClosure(self.w.main_code, (), "<main>")
            self.frames = [Frame(clos)]
            self._run_main_prelude = True
            try:
                self.loop(cap)
            except LimitExceeded:
                raise
            # <main> ran; now invoke user main() if present
            if "main" in self.w.funcs and self.uncaught is None:
                mc = self.w.global_closure("main")
                self.frames = [Frame(mc, [])]
                try:
                    self.loop(cap)
                except LimitExceeded:
                    raise
        else:
            mc = self.w.global_closure("main")
            self.frames = [Frame(mc, [])]
            try:
                self.loop(cap)
            except LimitExceeded:
                raise
        if self.events is not None and self.uncaught is None:
            self.ev("done", vrepr(self.result))
        return self.result

    # ---- core loop ----
    def loop(self, cap, floor=None):
        if floor is None:
            floor = self._floor
        w = self.w
        rec = self.events is not None
        fb = self.fb
        while self.frames:
            f = self.frames[-1]
            self.steps += 1
            if self.steps > cap:
                raise LimitExceeded("step limit exceeded")
            op, a, b, ln = f.code[f.pc]
            if rec:
                self.ev("op", f.code.name, f.pc, O.OPNAMES[op])
            f.pc += 1
            try:
                if op == O.CONST:
                    f.stack.append(a)
                elif op == O.LOADL:
                    f.stack.append(f.locals[a])
                elif op == O.BINOP:
                    r = f.stack.pop()
                    l = f.stack.pop()
                    if fb is not None:
                        _fb_add(fb["binop"], b,
                                (_tclass(l), _tclass(r)))
                    f.stack.append(self.binop(l, r, a))
                elif op == O.STOREL:
                    f.locals[a] = f.stack.pop()
                elif op == O.JF:
                    if not truthy(f.stack.pop()):
                        f.pc = a
                elif op == O.JMP:
                    f.pc = a
                elif op == O.CALL:
                    callee = f.stack.pop()
                    if type(callee) is not VClosure:
                        raise LangThrow("TypeError: call of non-function")
                    if self.profiler is not None:
                        self.profiler.count_func(callee.code.name)
                    n = a
                    argv = f.stack[len(f.stack) - n:] if n else []
                    if n:
                        del f.stack[len(f.stack) - n:]
                    if fb is not None:
                        _fb_add(fb["call"], b, id(callee))
                    if self.jit is not None:
                        res = self.jit.maybe_enter_call(
                            self, f, ln, callee, argv, b, recv=None, meth=None)
                        if res is not _NO_TRACE:
                            tag = res[0]
                            if tag == "ok":
                                f.stack.append(res[1])
                                continue
                            elif tag == "consumed":
                                continue
                    self.frames.append(Frame(callee, argv))
                elif op == O.MCALL:
                    argc, meth = a
                    recv = f.stack[len(f.stack) - 1 - argc]
                    if type(recv) is not VObject:
                        raise LangThrow("TypeError: method call on non-object")
                    m = recv.shape.cls.methods.get(meth)
                    if m is None:
                        raise LangThrow(
                            f"AttributeError: {recv.shape.cls.name}.{meth}")
                    if fb is not None:
                        _fb_add(fb["mcall"], b, recv.shape.sid)
                    argv = f.stack[len(f.stack) - argc:] if argc else []
                    if argc:
                        del f.stack[len(f.stack) - argc:]
                    f.stack.pop()  # receiver
                    argv = [recv] + argv
                    if self.profiler is not None:
                        self.profiler.count_func(m.code.name)
                    if self.jit is not None:
                        res = self.jit.maybe_enter_call(
                            self, f, ln, m, argv, b, recv=recv, meth=meth)
                        if res is not _NO_TRACE:
                            tag = res[0]
                            if tag == "ok":
                                f.stack.append(res[1])
                                continue
                            elif tag == "consumed":
                                continue
                    self.frames.append(Frame(m, argv))
                elif op == O.RET:
                    v = f.stack.pop()
                    hv = self.find_active_finally(f)
                    if hv is not None:
                        self.deliver_wrap(f, hv, RetWrap(v))
                        continue
                    self.frames.pop()
                    if len(self.frames) > floor:
                        self.frames[-1].stack.append(v)
                    elif len(self.frames) == floor and self._sub:
                        return v
                    else:
                        self.result = v
                elif op == O.JT:
                    if truthy(f.stack.pop()):
                        f.pc = a
                elif op == O.LOADG:
                    if a in w.vars:
                        f.stack.append(w.vars[a])
                    elif a in w.funcs:
                        f.stack.append(w.global_closure(a))
                    elif a in w.classes:
                        f.stack.append(w.classes[a])
                    else:
                        raise LangThrow(f"NameError: unknown global {a}")
                elif op == O.ALLOC:
                    k = w.classes.get(a)
                    if k is None:
                        raise LangThrow(f"NameError: unknown class {a}")
                    lid = w.next_lid()
                    o = VObject([], k.root_shape, lid)
                    if rec:
                        self.ev("alloc", b, lid, a)
                    f.stack.append(o)
                elif op == O.GETATTR:
                    o = f.stack.pop()
                    if fb is not None and type(o) is VObject:
                        _fb_add(fb["shape"], b, o.shape.sid)
                    if type(o) is not VObject:
                        raise LangThrow("TypeError: attr of non-object")
                    idx = o.shape.index.get(a)
                    if idx is None:
                        raise LangThrow(
                            f"AttributeError: no field {a} "
                            f"on {o.shape.cls.name}")
                    f.stack.append(o.slots[idx])
                elif op == O.SETATTR:
                    v = f.stack.pop()
                    o = f.stack.pop()
                    if fb is not None and type(o) is VObject:
                        _fb_add(fb["shape"], b, o.shape.sid)
                    if type(o) is not VObject:
                        raise LangThrow("TypeError: setattr on non-object")
                    o.set(a, v, w.shapes)
                    if rec:
                        self.ev("setf", b, o.lid, a, vrepr(v))
                elif op == O.IDXGET:
                    i = f.stack.pop()
                    o = f.stack.pop()
                    if fb is not None:
                        _fb_add(fb["idx"], b, _contkind(o))
                    f.stack.append(self.index_get(o, i))
                elif op == O.IDXSET:
                    v = f.stack.pop()
                    i = f.stack.pop()
                    o = f.stack.pop()
                    if fb is not None:
                        _fb_add(fb["idx"], b, _contkind(o))
                    self.index_set(o, i, v)
                elif op == O.LIST:
                    n = a
                    items = f.stack[len(f.stack) - n:] if n else []
                    if n:
                        del f.stack[len(f.stack) - n:]
                    f.stack.append(items)
                elif op == O.LEN:
                    v = f.stack.pop()
                    tv = type(v)
                    if tv is list:
                        f.stack.append(len(v))
                    elif tv is VArray:
                        f.stack.append(len(v.items))
                    elif tv is str:
                        f.stack.append(len(v))
                    else:
                        raise LangThrow("TypeError: len of non-list")
                elif op == O.PRINT:
                    v = f.stack.pop()
                    s = fmt(v)
                    self.out.append(s)
                    if rec:
                        self.ev("print", s)
                    f.stack.append(None)
                elif op == O.THROW:
                    v = f.stack.pop()
                    if rec:
                        self.ev("throw", vrepr(v))
                    self.unwind(LangThrow(v), f, ln)
                elif op == O.TRYPUSH:
                    f.handlers.append({"kind": a[0], "pc": a[1],
                                       "depth": len(f.stack), "active": True})
                elif op == O.TRYPOP:
                    for h in reversed(f.handlers):
                        if h["active"]:
                            h["active"] = False
                            break
                elif op == O.ENDFINALLY:
                    st = f.stack
                    if st and type(st[-1]) in (ExcWrap, RetWrap):
                        wrap = st.pop()
                        v = wrap.value
                        if type(wrap) is ExcWrap:
                            if rec:
                                self.ev("throw", vrepr(v))
                            self.unwind(LangThrow(v), f, ln)
                        else:
                            hv = self.find_active_finally(f)
                            if hv is not None:
                                self.deliver_wrap(f, hv, RetWrap(v))
                                continue
                            self.frames.pop()
                            if self.frames:
                                self.frames[-1].stack.append(v)
                            elif len(self.frames) == floor and self._sub:
                                return v
                            else:
                                self.result = v
                elif op == O.BACKEDGE:
                    if self.profiler is not None:
                        self.profiler.count_backedge(f, a, b)
                    if self.jit is not None:
                        self.jit.maybe_osr(self, f, a, b, ln)
                elif op == O.FN:
                    pnames, sub = f.code.const_fns[a]
                    caps = tuple(f.locals[i] for i in b)
                    f.stack.append(VClosure(sub, caps, sub.name))
                elif op == O.IS:
                    r = f.stack.pop()
                    l = f.stack.pop()
                    tl = type(l)
                    if tl is VObject or tl is VArray or tl is VClosure:
                        f.stack.append(l is r)
                    else:
                        f.stack.append(eq(l, r))
                elif op == O.UNOP:
                    v = f.stack.pop()
                    if a == "not":
                        f.stack.append(not truthy(v))
                    else:
                        tv = type(v)
                        if tv is int or tv is float:
                            f.stack.append(-v)
                        else:
                            raise LangThrow("TypeError: unary minus on non-number")
                elif op == O.POP:
                    f.stack.pop()
                elif op == O.NOP:
                    pass
                elif op == O.STOREG:
                    w.vars[a] = f.stack.pop()
                else:
                    raise RuntimeError(f"bad opcode {op}")
            except LangThrow as ex:
                self.unwind(ex, f, ln)

    # ---- runtime helper ops shared with the JIT codegen ----
    def do_print(self, v):
        sv = fmt(v)
        self.out.append(sv)
        if self.events is not None:
            self.ev("print", sv)

    def ev_setf(self, site, lid, name, v):
        if self.events is not None:
            self.ev("setf", site, lid, name, vrepr(v))

    def generic_len(self, v):
        tv = type(v)
        if tv is list:
            return len(v)
        if tv is VArray:
            return len(v.items)
        if tv is str:
            return len(v)
        raise LangThrow("TypeError: len of non-list")

    def generic_getattr(self, o, name):
        to = type(o)
        if to is not VObject:
            raise LangThrow("TypeError: attr of non-object")
        idx = o.shape.index.get(name)
        if idx is None:
            raise LangThrow(f"AttributeError: no field {name} "
                            f"on {o.shape.cls.name}")
        return o.slots[idx]

    def generic_setattr(self, o, name, v, site=0):
        to = type(o)
        if to is not VObject:
            raise LangThrow("TypeError: setattr on non-object")
        o.set(name, v, self.w.shapes)
        self.ev_setf(site, o.lid, name, v)
        return None

    def exec_sub(self, clos, args):
        """Run a call interpreted while a trace is being recorded; isolated
        from the suspended real frames below `base`."""
        base = len(self.frames)
        saved_floor = self._floor
        saved_sub = self._sub
        self._floor = base
        self._sub = True
        self.frames.append(Frame(clos, args))
        try:
            return self.loop(self.step_cap, floor=base)
        finally:
            self._floor = saved_floor
            self._sub = saved_sub

    # ---- unwinding ----
    def unwind(self, ex, origin_f, origin_ln):
        """Deliver an in-flight exception through the explicit frame stack."""
        started = False
        while self.frames:
            cf = self.frames[-1]
            h = self.innermost_handler(cf)
            if h is not None:
                del cf.stack[h["depth"]:]
                h["active"] = False
                if h["kind"] == "catch":
                    cf.stack.append(ex.value)
                    if self.events is not None:
                        self.ev("catch", vrepr(ex.value))
                else:
                    cf.stack.append(ExcWrap(ex.value))
                cf.pc = h["pc"]
                return
            line = origin_ln if (not started and cf is origin_f) \
                else cf.code[cf.pc - 1][3]
            ex.add(cf.code.name, line, cf.pc - 1)
            started = True
            self.frames.pop()
            if len(self.frames) < self._floor:
                raise ex
        self.uncaught = (ex.value, ex.tb)
        self.result = None
        self.frames = []

    @staticmethod
    def innermost_handler(f):
        for h in reversed(f.handlers):
            if h["active"]:
                return h
        return None

    def find_active_finally(self, f):
        for h in reversed(f.handlers):
            if h["active"] and h["kind"] == "finally":
                return h
        return None

    def deliver_wrap(self, f, h, wrap):
        del f.stack[h["depth"]:]
        h["active"] = False
        f.stack.append(wrap)
        f.pc = h["pc"]

    # ---- deopt landing ----
    def deopt_resume(self, meta, payload, pending_exc, mode="replace"):
        """Rebuild interpreter frames from metadata. mode='replace': swap the
        current real frame (OSR exit / in-frame trace). mode='push': keep the
        calling frame intact and push the whole reconstructed chain (call
        entry)."""
        frames = materialize_frames(self, meta, payload)
        cur = self.frames[-1]
        if mode == "replace":
            assert frames[0][1].code.name == cur.code.name, \
                "deopt outermost frame mismatch"
            self.frames[-1] = frames[0][1]
            rest = frames[1:]
        else:
            rest = frames
        for _fname, fr in rest:
            self.frames.append(fr)
        if pending_exc is not None:
            self.route_pending_exception(pending_exc, frames)
        return None

    def route_pending_exception(self, exc_value, frames):
        """Find handler among reconstructed frames; synthesize traceback for
        skipped ones; otherwise continue unwinding through real frames."""
        ex = LangThrow(exc_value)
        n = len(frames)
        # search reconstructed chain innermost-first (list is outermost-first)
        for idx in range(n - 1, -1, -1):
            fname, fr = frames[idx]
            h = self.innermost_handler(fr)
            if h is not None:
                del fr.stack[h["depth"]:]
                h["active"] = False
                if h["kind"] == "catch":
                    fr.stack.append(ex.value)
                    if self.events is not None:
                        self.ev("catch", vrepr(ex.value))
                else:
                    fr.stack.append(ExcWrap(ex.value))
                fr.pc = h["pc"]
                extra = n - 1 - idx          # deeper frames to discard
                if extra:
                    del self.frames[len(self.frames) - extra:]
                return
        # no handler in the reconstructed region: record tb for each
        # reconstructed frame innermost-first, drop them, keep unwinding.
        for idx in range(n - 1, -1, -1):
            fname, fr = frames[idx]
            ex.add(fname, fr.code[fr.pc - 1][3], fr.pc - 1)
        del self.frames[len(self.frames) - n:]
        self.unwind(ex, None, None)

    # ---- semantic ops shared with JIT ----
    def binop(self, l, r, op):
        tl, tr = type(l), type(r)
        if op == "==":
            return eq(l, r)
        if op == "!=":
            return not eq(l, r)
        if op == "+":
            if tl is int and tr is int:
                return l + r
            if (tl is int or tl is float) and (tr is int or tr is float):
                return l + r
            if tl is str and tr is str:
                return l + r
            if tl is list and tr is list:
                return l + r
            raise LangThrow(f"TypeError: + on {tl.__name__},{tr.__name__}")
        if op == "-":
            if is_num(l) and is_num(r):
                return l - r
            raise LangThrow("TypeError: - requires numbers")
        if op == "*":
            if is_num(l) and is_num(r):
                return l * r
            raise LangThrow("TypeError: * requires numbers")
        if op == "/":
            if is_num(l) and is_num(r):
                if r == 0:
                    raise LangThrow("ArithmeticError: division by zero")
                return l / r
            raise LangThrow("TypeError: / requires numbers")
        if op == "%":
            if is_num(l) and is_num(r):
                if r == 0:
                    raise LangThrow("ArithmeticError: modulo by zero")
                return l % r
            raise LangThrow("TypeError: % requires numbers")
        if op in ("<", "<=", ">", ">="):
            if (is_num(l) and is_num(r)) or (tl is str and tr is str):
                if op == "<":
                    return l < r
                if op == "<=":
                    return l <= r
                if op == ">":
                    return l > r
                return l >= r
            raise LangThrow(f"TypeError: {op} on incomparable")
        raise LangThrow(f"TypeError: unknown op {op}")

    def index_get(self, o, i):
        ti = type(i)
        if ti is not int:
            if ti is bool:
                pass
            raise LangThrow("TypeError: index must be integer")
        to = type(o)
        if to is list:
            if 0 <= i < len(o):
                return o[i]
            raise LangThrow(f"IndexError: {i} out of range")
        if to is VArray:
            if 0 <= i < len(o.items):
                return o.items[i]
            raise LangThrow(f"IndexError: {i} out of range")
        if to is str:
            if 0 <= i < len(o):
                return o[i]
            raise LangThrow(f"IndexError: {i} out of range")
        raise LangThrow("TypeError: index of non-list")

    def index_set(self, o, i, v):
        ti = type(i)
        if ti is not int:
            raise LangThrow("TypeError: index must be integer")
        to = type(o)
        if to is list:
            if 0 <= i < len(o):
                o[i] = v
                return
            raise LangThrow(f"IndexError: {i} out of range")
        if to is VArray:
            if 0 <= i < len(o.items):
                o.items[i] = v
                return
            raise LangThrow(f"IndexError: {i} out of range")
        raise LangThrow("TypeError: index-set of non-list")


# ---- deopt frame materialization ----
def materialize_frames(interp, meta, payload):
    """Build (name, Frame) pairs outermost-first from DeoptMeta + payload."""
    from .jit.deopt import build_frames
    return build_frames(interp, meta, payload)


# ---- full-state snapshot ----
def snapshot_state(interp):
    """Canonical snapshot: frame chain + operand stacks + reachable heap."""
    heap = {}
    visited = set()

    def walk(v):
        t = type(v)
        if t is VObject:
            if v.lid in visited:
                return
            visited.add(v.lid)
            fields = {}
            for k, i in v.shape.index.items():
                fields[k] = vrepr_walk(v.slots[i])
            heap[v.lid] = ("obj", v.shape.cls.name, fields)
            for k, i in sorted(v.shape.index.items()):
                walk(v.slots[i])
        elif t is VArray:
            if v.lid in visited:
                return
            visited.add(v.lid)
            heap[v.lid] = ("arr", tuple(vrepr_walk(x) for x in v.items))
            for x in v.items:
                walk(x)
        elif t is list:
            for x in v:
                walk(x)

    def vrepr_walk(v):
        return vrepr(v)

    frames = []
    roots = []
    for f in interp.frames:
        roots.extend(f.locals)
        roots.extend(f.stack)
        frames.append((f.code.name, f.pc,
                       tuple(vrepr(x) for x in f.locals),
                       tuple(vrepr(x) for x in f.stack),
                       tuple((h["kind"], h["pc"], h["depth"], h["active"])
                             for h in f.handlers)))
    for v in interp.w.vars.values():
        roots.append(v)
    for r in roots:
        walk(r)
    return {"frames": frames, "heap": dict(sorted(heap.items())),
            "out": list(interp.out)}


def _tclass(v):
    t = type(v)
    if t is int:
        return "int"
    if t is float:
        return "float"
    if t is str:
        return "str"
    return "other"


def _contkind(o):
    t = type(o)
    if t is list or t is VArray:
        return "list"
    if t is str:
        return "str"
    return "other"


def _fb_add(d, key, val):
    s = d.get(key)
    if s is None:
        d[key] = {val}
        return
    if val not in s and len(s) < 4:
        s.add(val)
