"""Deoptimization metadata and interpreter-frame materialization.

Slot encodings (in DeoptFrameMeta.locals / .stack):
  ("r", regname)      value lives in a register of the payload
  ("c", value)        compile-time constant
  ("m", rec_key)      scalar-replaced allocation -> materialize once per rec_key

Materialization records:
  rec_key -> {"cls": class name, "lid_reg": regname, "fields": {f: Slot}}
Objects materialized for the same rec_key inside one deopt share identity.
"""


class DeoptFrameMeta:
    __slots__ = ("codename", "closure_ref", "pc_next", "nlocals",
                 "locals", "stack", "handlers")

    def __init__(self, codename, closure_ref, pc_next, nlocals,
                 locals_, stack, handlers):
        self.codename = codename
        self.closure_ref = closure_ref   # ('global',name)|('method',cls,meth)|('obj',closure)
        self.pc_next = pc_next
        self.nlocals = nlocals
        self.locals = locals_
        self.stack = stack
        self.handlers = handlers         # list of (kind,pc,depth,active)


class DeoptMeta:
    __slots__ = ("mid", "key", "frames", "epoch", "trace_name",
                 "_rec_drafts", "recs", "raise_used", "trace_ref")

    def __init__(self, mid, key, frames, epoch, trace_name=""):
        self.mid = mid
        self.key = key                   # stable guard key for force-deopt
        self.frames = frames             # outermost-first (symbolic until
                                         # finalized post-regalloc)
        self.epoch = epoch
        self.trace_name = trace_name
        self._rec_drafts = {}
        self.recs = {}
        self.raise_used = False


def resolve_closure(interp, ref):
    kind = ref[0]
    if kind == "global":
        return interp.w.global_closure(ref[1])
    if kind == "method":
        kls = interp.w.classes[ref[1]]
        return kls.methods[ref[2]]
    return ref[1]


def build_frames(interp, meta, payload):
    """Return [(name, Frame)] outermost-first from meta + payload."""
    from ..interp import Frame
    memo = {}

    def slot_value(slot):
        tag = slot[0]
        if tag == "c":
            return slot[1]
        if tag == "r":
            return payload[slot[1]]
        # materialize a scalar-replaced allocation (shared per rec_key)
        rk = slot[1]
        o = memo.get(rk)
        if o is not None:
            return o
        rec = meta.recs[rk]
        lid = payload[rec["lid_reg"]]
        kls = interp.w.classes[rec["cls"]]
        shape = kls.root_shape
        vals = []
        for fname in rec["keys"]:
            shape = shape.add_field(fname, interp.w.shapes)
            vals.append(slot_value(rec["fields"][fname]))
        o = VObjectT(vals, shape, lid)
        memo[rk] = o
        return o

    out = []
    for fm in meta.frames:
        clos = resolve_closure(interp, fm.closure_ref)
        fr = Frame(clos)
        fr.pc = fm.pc_next
        fr.locals = [slot_value(s) for s in fm.locals]
        fr.stack = [slot_value(s) for s in fm.stack]
        fr.handlers = [{"kind": k, "pc": p, "depth": d, "active": act}
                       for (k, p, d, act) in fm.handlers]
        out.append((fm.codename, fr))
    return out


def attach_recs(meta, recs):
    meta.recs = recs


from ..values import VObject as VObjectT  # noqa: E402
