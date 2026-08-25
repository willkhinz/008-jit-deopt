"""Bytecode opcode definitions for the Onyx VM."""

# code rows are (op, a, b, line)

CONST = 1        # a=const value
LOADL = 2        # a=local index
STOREL = 3       # a=local index
LOADG = 4        # a=global name
STOREG = 5       # a=global name
BINOP = 6        # a=op string, b=site id
UNOP = 7         # a=op string, b=site id
JMP = 8          # a=target pc
JF = 9           # a=target pc (pops condition)
JT = 10          # a=target pc (pops condition)
CALL = 11        # a=argc, b=site id
MCALL = 12       # a=(argc, methname), b=site id
RET = 13         # pops return value (None -> nil)
ALLOC = 14       # a=class name, b=site id
GETATTR = 15     # a=field name, b=site id
SETATTR = 16     # a=field name, b=site id
IDXGET = 17      # b=site id
IDXSET = 18      # b=site id
LIST = 19        # a=n elements
LEN = 20         # b=site id
PRINT = 21
THROW = 22
TRYPUSH = 23     # a=(kind,handler_pc), b=stack depth at push
TRYPOP = 24
ENDFINALLY = 25
BACKEDGE = 26    # a=loop id, b=site id
FN = 27          # a=index into const_fns, b=tuple of captured local indices
IS = 28
NOP = 29
POP = 30

OPNAMES = {
    CONST: "CONST", LOADL: "LOADL", STOREL: "STOREL", LOADG: "LOADG",
    STOREG: "STOREG", BINOP: "BINOP", UNOP: "UNOP", JMP: "JMP", JF: "JF",
    JT: "JT", CALL: "CALL", MCALL: "MCALL", RET: "RET", ALLOC: "ALLOC",
    GETATTR: "GETATTR", SETATTR: "SETATTR", IDXGET: "IDXGET", IDXSET: "IDXSET",
    LIST: "LIST", LEN: "LEN", PRINT: "PRINT", THROW: "THROW",
    TRYPUSH: "TRYPUSH", TRYPOP: "TRYPOP", ENDFINALLY: "ENDFINALLY",
    BACKEDGE: "BACKEDGE", FN: "FN", IS: "IS", NOP: "NOP", POP: "POP",
}


class Code:
    __slots__ = ("name", "params", "nargs", "nlocals", "code", "const_fns")

    def __init__(self, name, params, nlocals, code, const_fns):
        self.name = name
        self.params = params          # local indices of params (+captures)
        self.nargs = 0                # number of caller-supplied args
        self.nlocals = nlocals
        self.code = code              # list of (op, a, b, line)
        self.const_fns = const_fns    # list of (param_names, Code)

    def __len__(self):
        return len(self.code)

    def __getitem__(self, i):
        return self.code[i]

    def disasm(self):
        out = []
        for i, (op, a, b, ln) in enumerate(self.code):
            out.append(f"{i:4d} {ln:4d} {OPNAMES.get(op, op):10s} {a!r} {b!r}")
        return "\n".join(out)
