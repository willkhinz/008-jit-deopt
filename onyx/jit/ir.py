"""Trace SSA IR for the Onyx JIT."""


class SVal:
    __slots__ = ("vid", "kind", "const", "entry", "back", "rt", "aux")

    _next = [0]

    def __init__(self, kind, const=None, entry=None, back=None):
        SVal._next[0] += 1
        self.vid = SVal._next[0]
        self.kind = kind          # 'const' | 'arg' | 'phi' | 'alloc'
        self.const = const
        self.entry = entry
        self.back = back
        self.rt = None            # runtime mirror value while recording
        self.aux = None           # for 'alloc': AllocNode

    def __repr__(self):
        if self.kind == "const":
            return f"c{self.vid}({self.const!r})"
        if self.kind == "phi":
            return f"p{self.vid}"
        return f"a{self.vid}"


class AllocNode:
    """A (possibly scalar-replaced) allocation recorded in a trace."""
    __slots__ = ("aid", "cls_name", "lid", "fields", "escaped", "site")

    def __init__(self, aid, cls_name, lid, site):
        self.aid = aid
        self.cls_name = cls_name
        self.lid = lid            # SVal holding the logical id
        self.fields = {}          # fname -> SVal
        self.escaped = False
        self.site = site


class Ins:
    __slots__ = ("op", "args", "aux", "site", "out", "fname", "pc", "opname",
                 "line")

    def __init__(self, op, args=(), aux=None, site=0, out=None,
                 fname="", pc=-1, opname="", line=0):
        self.op = op
        self.args = list(args)
        self.aux = aux
        self.site = site
        self.out = out
        self.fname = fname
        self.pc = pc
        self.opname = opname
        self.line = line

    def __repr__(self):
        return (f"{self.op:14s} {[(a.kind[0]+str(a.vid)) for a in self.args]} "
                f"-> {self.out} @{self.fname}:{self.pc}")


# ops
GUARD_INT = "guard_int"
GUARD_NUM = "guard_num"
GUARD_STR = "guard_str"
GUARD_LIST = "guard_list"
GUARD_OBJ = "guard_obj"
GUARD_SHAPE = "guard_shape"          # aux=(sid, cls_method_version)
GUARD_TARGET = "guard_target"        # aux=closure object
GUARD_RANGE = "guard_range"          # idx,len
GUARD_NONZERO = "guard_nonzero"
BINOP = "bin"                        # aux=op
LOADF = "loadf"                      # aux=fname
STOREF = "storef"
ALLOC = "alloc"                      # aux=cls_name ; out=AllocNode marker val
CALLG = "callg"                      # generic call: args=(clos,[args...])
PRINTV = "printv"
LENOF = "lenof"
IDXGET = "idxget"
IDXSET = "idxset"
THROWV = "throwv"
MAKEFN = "makefn"                    # aux=(code, ncaps) args=capture svals
NOTV = "notv"
NEGV = "negv"
ISOP = "isop"


class TraceIR:
    """Linear trace with loop header phis."""

    def __init__(self):
        self.ins = []
        self.phis = []
        self.loop = False
        self.closed = None        # 'loop' | 'ret' | 'raise'
        self.ret_sv = None
        self.exit_raise_meta = None
        self.exit_backedge_meta = None
        self.exit_deopt_meta = None
        self.entry_vals = []
        self.metas = []
        self.alloc_map = {}
        self.meta_repl = {}
        self.allocs = {}          # aid -> AllocNode

    def append(self, *a, **k):
        ins = Ins(*a, **k)
        self.ins.append(ins)
        return ins
