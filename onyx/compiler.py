"""AST -> bytecode compiler.

Site ids (one per potentially-optimized operation) and loop ids are assigned
sequentially at compile time; they are stable across engines because the
interpreter and the JIT share compiled Code objects.
"""
from . import opcodes as O
opcodes_Code = O.Code
from .syntax import parse


class FnCompiler:
    def __init__(self, top, name, params):
        self.top = top
        self.name = name
        self.params = params
        self.locals = list(params)
        self.lidx = {p: i for i, p in enumerate(params)}
        self.code = []
        self.const_fns = []
        self._scratch = None

    # ---- helpers ----
    def emit(self, op, a=None, b=None, line=0):
        self.code.append((op, a, b, line))

    def here(self):
        return len(self.code)

    def patch(self, addr, a):
        op, _a, b, ln = self.code[addr]
        self.code[addr] = (op, a, b, ln)

    def local(self, name):
        i = self.lidx.get(name)
        if i is None:
            i = len(self.locals)
            self.locals.append(name)
            self.lidx[name] = i
        return i

    def scratch(self):
        if self._scratch is None:
            self._scratch = self.local("#s")
        return self._scratch

    def scratch2(self):
        if getattr(self, "_scratch2", None) is None:
            self._scratch2 = self.local("#t")
        return self._scratch2

    # ---- entry ----
    def compile(self, body):
        for s in body:
            self.stmt(s)
        self.emit(O.CONST, None, None, 0)
        self.emit(O.RET, None, None, 0)
        return O.Code(self.name, None, len(self.locals),
                      self.code, self.const_fns)

    # ---- statements ----
    def stmt(self, s):
        k = s["kind"]
        ln = s["line"]
        if k == "nop":
            pass
        elif k == "block":
            for x in s["body"]:
                self.stmt(x)
        elif k == "var":
            if s["expr"] is not None:
                self.expr(s["expr"])
            else:
                self.emit(O.CONST, None, None, ln)
            idx = self.local(s["name"])
            self.emit(O.STOREL, idx, None, ln)
        elif k == "assign":
            self.assign(s["target"], s["expr"], ln)
        elif k == "exprstmt":
            self.expr(s["expr"])
            idx = self.scratch()
            self.emit(O.STOREL, idx, None, ln)
        elif k == "if":
            self.expr(s["cond"])
            jf = self.here()
            self.emit(O.JF, None, None, ln)
            for x in s["then"]:
                self.stmt(x)
            jend = None
            if s["orelse"]:
                jend = self.here()
                self.emit(O.JMP, None, None, ln)
            self.patch(jf, self.here())
            for x in s["orelse"]:
                self.stmt(x)
            if jend is not None:
                self.patch(jend, self.here())
        elif k == "while":
            lid = self.top.loop_id()
            head = self.here()
            self.expr(s["cond"])
            jexit = self.here()
            self.emit(O.JF, None, None, ln)
            for x in s["body"]:
                self.stmt(x)
            self.emit(O.BACKEDGE, lid, self.top.site(), ln)
            self.emit(O.JMP, head, None, ln)
            self.patch(jexit, self.here())
        elif k == "for":
            it_idx = self.local("#it")
            iv_idx = self.local("#iv")
            n_idx = self.local("#n")
            self.expr(s["iter"])
            self.emit(O.STOREL, it_idx, None, ln)
            self.emit(O.CONST, 0, None, ln)
            self.emit(O.STOREL, iv_idx, None, ln)
            self.emit(O.LOADL, it_idx, None, ln)
            self.emit(O.LEN, None, self.top.site(), ln)
            self.emit(O.STOREL, n_idx, None, ln)
            lid = self.top.loop_id()
            head = self.here()
            self.emit(O.LOADL, iv_idx, None, ln)
            self.emit(O.LOADL, n_idx, None, ln)
            self.emit(O.BINOP, "<", self.top.site(), ln)
            jexit = self.here()
            self.emit(O.JF, None, None, ln)
            self.emit(O.LOADL, it_idx, None, ln)
            self.emit(O.LOADL, iv_idx, None, ln)
            self.emit(O.IDXGET, None, self.top.site(), ln)
            vidx = self.local(s["var"])
            self.emit(O.STOREL, vidx, None, ln)
            for x in s["body"]:
                self.stmt(x)
            self.emit(O.LOADL, iv_idx, None, ln)
            self.emit(O.CONST, 1, None, ln)
            self.emit(O.BINOP, "+", self.top.site(), ln)
            self.emit(O.STOREL, iv_idx, None, ln)
            self.emit(O.BACKEDGE, lid, self.top.site(), ln)
            self.emit(O.JMP, head, None, ln)
            self.patch(jexit, self.here())
        elif k == "return":
            if s["expr"] is not None:
                self.expr(s["expr"])
            else:
                self.emit(O.CONST, None, None, ln)
            self.emit(O.RET, None, None, ln)
        elif k == "throw":
            self.expr(s["expr"])
            self.emit(O.THROW, None, None, ln)
        elif k == "try":
            self.try_stmt(s, ln)
        else:
            raise SyntaxError(f"unknown stmt {k}")

    def assign(self, target, expr, ln):
        k = target["kind"]
        if k == "name":
            self.expr(expr)
            idx = self.local(target["name"])
            self.emit(O.STOREL, idx, None, ln)
        elif k == "getattr":
            self.expr(target["obj"])
            self.expr(expr)
            self.emit(O.SETATTR, target["name"], self.top.site(), ln)
        elif k == "index":
            self.expr(target["obj"])
            self.expr(target["idx"])
            self.expr(expr)
            self.emit(O.IDXSET, None, self.top.site(), ln)
        else:
            raise SyntaxError("bad target")

    # try{A}catch(e){C}finally{F}
    #   TRYPUSH(fin)              ; patched with fin_pc
    #     TRYPUSH(catch)          ; patched with catch_pc
    #       A
    #     TRYPOP
    #     JMP join
    #   catch_pc: STOREL e ; C
    #   join:      TRYPOP   ; pops catch handler if still active... see note
    #   fin_pc:    F ; ENDFINALLY
    #
    # Note: handler stack per frame. On success path both TRYPOPs run before F.
    # On exception, delivery consumes exactly one handler.
    def try_stmt(self, s, ln):
        has_catch = bool(s["catch_body"]) or s["catch_var"] is not None
        has_fin = bool(s["finally_body"])
        if not has_catch and not has_fin:
            for x in s["body"]:
                self.stmt(x)
            return
        fin_push = None
        if has_fin:
            fin_push = self.here()
            self.emit(O.TRYPUSH, ("finally", None), None, ln)
        catch_push = None
        if has_catch:
            catch_push = self.here()
            self.emit(O.TRYPUSH, ("catch", None), None, ln)
        for x in s["body"]:
            self.stmt(x)
        join = None
        if has_catch:
            self.emit(O.TRYPOP, None, None, ln)
            jto_join = self.here()
            self.emit(O.JMP, None, None, ln)
            catch_pc = self.here()
            self.patch(catch_push, ("catch", catch_pc))
            if s["catch_var"]:
                idx = self.local(s["catch_var"])
                self.emit(O.STOREL, idx, None, ln)
            for x in s["catch_body"]:
                self.stmt(x)
            join = self.here()
            self.patch(jto_join, join)
            if has_fin:
                # success path of try/catch falls into finally fallthrough;
                # the finally TRYPUSH is still active -> pop it here so the
                # delivery path (exception) is the only way to enter fin_pc
                # with a wrap on the stack.  Fallthrough enters fin_pc after
                # this TRYPOP with no wrap.
                self.emit(O.TRYPOP, None, None, ln)
        if has_fin:
            fin_pc = self.here()
            self.patch(fin_push, ("finally", fin_pc))
            if not has_catch:
                # plain try/finally: pop handler on success path
                self.emit(O.TRYPOP, None, None, ln)
            for x in s["finally_body"]:
                self.stmt(x)
            self.emit(O.ENDFINALLY, None, None, ln)

    # ---- expressions ----
    def expr(self, e):
        k = e["kind"]
        ln = e["line"]
        if k == "num":
            self.emit(O.CONST, e["val"], None, ln)
        elif k == "str":
            self.emit(O.CONST, e["val"], None, ln)
        elif k == "bool":
            self.emit(O.CONST, e["val"], None, ln)
        elif k == "nil":
            self.emit(O.CONST, None, None, ln)
        elif k == "name":
            idx = self.lidx.get(e["name"])
            if idx is not None:
                self.emit(O.LOADL, idx, None, ln)
            else:
                self.emit(O.LOADG, e["name"], None, ln)
        elif k == "bin":
            op = e["op"]
            if op == "and" or op == "or":
                tmp = self.scratch()
                self.expr(e["l"])
                self.emit(O.STOREL, tmp, None, ln)
                self.emit(O.LOADL, tmp, None, ln)
                jskip = self.here()
                self.emit(O.JT if op == "or" else O.JF, None, None, ln)
                self.emit(O.POP, None, None, ln)
                self.expr(e["r"])
                self.patch(jskip, self.here())
            elif op == "is":
                self.expr(e["l"])
                self.expr(e["r"])
                self.emit(O.IS, None, self.top.site(), ln)
            else:
                self.expr(e["l"])
                self.expr(e["r"])
                self.emit(O.BINOP, op, self.top.site(), ln)
        elif k == "un":
            if e["op"] == "not":
                self.expr(e["e"])
                self.emit(O.UNOP, "not", self.top.site(), ln)
            else:
                self.emit(O.CONST, 0, None, ln)
                self.expr(e["e"])
                self.emit(O.BINOP, "-", self.top.site(), ln)
        elif k == "call":
            if e["name"] == "print" and len(e["args"]) == 1:
                self.expr(e["args"][0])
                self.emit(O.PRINT, None, None, ln)
                return
            if e["name"] == "len" and len(e["args"]) == 1:
                self.expr(e["args"][0])
                self.emit(O.LEN, None, self.top.site(), ln)
                return
            for a in e["args"]:
                self.expr(a)
            idx = self.lidx.get(e["name"])
            if idx is not None:
                self.emit(O.LOADL, idx, None, ln)
            else:
                self.emit(O.LOADG, e["name"], None, ln)
            self.emit(O.CALL, len(e["args"]), self.top.site(), ln)
        elif k == "mcall":
            self.expr(e["obj"])
            for a in e["args"]:
                self.expr(a)
            self.emit(O.MCALL, (len(e["args"]), e["name"]), self.top.site(), ln)
        elif k == "getattr":
            self.expr(e["obj"])
            self.emit(O.GETATTR, e["name"], self.top.site(), ln)
        elif k == "index":
            self.expr(e["obj"])
            self.expr(e["idx"])
            self.emit(O.IDXGET, None, self.top.site(), ln)
        elif k == "new":
            cname = e["cls"]
            tmp = self.scratch2()
            self.emit(O.ALLOC, cname, self.top.site(), ln)
            self.emit(O.STOREL, tmp, None, ln)
            self.emit(O.LOADL, tmp, None, ln)
            for a in e["args"]:
                self.expr(a)
            self.emit(O.MCALL, (len(e["args"]), "init"), self.top.site(), ln)
            sc = self.scratch()
            self.emit(O.STOREL, sc, None, ln)
            self.emit(O.LOADL, tmp, None, ln)
        elif k == "listlit":
            for it in e["items"]:
                self.expr(it)
            self.emit(O.LIST, len(e["items"]), None, ln)
        elif k == "fnexpr":
            read = collect_reads(e["body"])
            assigned_in = collect_assigned(e["body"])
            caps = [n for n in dict.fromkeys(read)
                    if n in self.lidx and n not in assigned_in]
            cap_idx = tuple(self.lidx[n] for n in caps)
            sub = FnCompiler(self.top, "<fnexpr>", e["params"])
            for nm in caps:
                sub.local(nm)          # captured names become trailing slots
            body_code = sub.compile(e["body"])
            all_params = e["params"] + caps
            body_code.params = [sub.lidx[pn] for pn in all_params]
            body_code.nargs = len(e["params"])
            _resolve_nested(body_code, self.top)
            fidx = len(self.const_fns)
            self.const_fns.append((all_params, body_code))
            self.emit(O.FN, fidx, cap_idx, ln)
        else:
            raise SyntaxError(f"unknown expr {k}")


def collect_reads(body):
    reads = []

    def walk_expr(e):
        if not isinstance(e, dict):
            return
        k = e.get("kind")
        if k == "name":
            reads.append(e["name"])
        elif k == "bin":
            walk_expr(e["l"]); walk_expr(e["r"])
        elif k == "un":
            walk_expr(e["e"])
        elif k == "call":
            for a in e["args"]:
                walk_expr(a)
        elif k == "mcall":
            walk_expr(e["obj"])
            for a in e["args"]:
                walk_expr(a)
        elif k == "getattr":
            walk_expr(e["obj"])
        elif k == "index":
            walk_expr(e["obj"]); walk_expr(e["idx"])
        elif k == "new":
            for a in e["args"]:
                walk_expr(a)
        elif k == "listlit":
            for it in e["items"]:
                walk_expr(it)

    def walk_target(t):
        if t.get("kind") == "getattr":
            walk_expr(t["obj"])
        elif t.get("kind") == "index":
            walk_expr(t["obj"]); walk_expr(t["idx"])

    def walk_stmt(s):
        if not isinstance(s, dict):
            return
        k = s.get("kind")
        if k == "var":
            if s["expr"] is not None:
                walk_expr(s["expr"])
        elif k == "assign":
            walk_target(s["target"])
            walk_expr(s["expr"])
        elif k == "exprstmt":
            walk_expr(s["expr"])
        elif k == "if":
            walk_expr(s["cond"])
            for x in s["then"]:
                walk_stmt(x)
            for x in s["orelse"]:
                walk_stmt(x)
        elif k == "while":
            walk_expr(s["cond"])
            for x in s["body"]:
                walk_stmt(x)
        elif k == "for":
            walk_expr(s["iter"])
            for x in s["body"]:
                walk_stmt(x)
        elif k == "return":
            if s["expr"] is not None:
                walk_expr(s["expr"])
        elif k == "throw":
            walk_expr(s["expr"])
        elif k == "try":
            for x in s["body"]:
                walk_stmt(x)
            for x in s["catch_body"]:
                walk_stmt(x)
            for x in s["finally_body"]:
                walk_stmt(x)
        elif k == "block":
            for x in s["body"]:
                walk_stmt(x)

    for s in body:
        walk_stmt(s)
    return reads


def collect_assigned(body):
    out = set()

    def walk_stmt(s):
        if not isinstance(s, dict):
            return
        k = s.get("kind")
        if k == "var":
            out.add(s["name"])
        elif k == "assign":
            if s["target"]["kind"] == "name":
                out.add(s["target"]["name"])
        elif k == "if":
            for x in s["then"]:
                walk_stmt(x)
            for x in s["orelse"]:
                walk_stmt(x)
        elif k == "while":
            for x in s["body"]:
                walk_stmt(x)
        elif k == "for":
            out.add(s["var"])
            for x in s["body"]:
                walk_stmt(x)
        elif k == "try":
            for x in s["body"]:
                walk_stmt(x)
            if s["catch_var"]:
                out.add(s["catch_var"])
            for x in s["catch_body"]:
                walk_stmt(x)
            for x in s["finally_body"]:
                walk_stmt(x)
        elif k == "block":
            for x in s["body"]:
                walk_stmt(x)

    for s in body:
        walk_stmt(s)
    return out


class Compiler:
    def __init__(self):
        self.site_counter = 0
        self.loop_counter = 0

    def site(self):
        self.site_counter += 1
        return self.site_counter

    def loop_id(self):
        self.loop_counter += 1
        self.loop_counter += 0
        v = self.loop_counter - 1
        return v

    def compile_fn(self, name, params, body):
        fc = FnCompiler(self, name, params)
        code = fc.compile(body)
        code.params = [fc.lidx[p] for p in params]
        code.nargs = len(params)
        _resolve_nested(code, self)
        return code

    def compile_module(self, src):
        mod = parse(src)
        funcs = {}
        classes = []
        main_body = list(mod["globals"])
        for d in mod["defs"]:
            funcs[d["name"]] = self.compile_fn(d["name"], d["params"], d["body"])
        for c in mod["classes"]:
            ms = [(m["name"],
                   self.compile_fn(f"{c['name']}.{m['name']}",
                                   m["params"], m["body"]))
                  for m in c["methods"]]
            classes.append((c["name"], ms))
        main_code = self.compile_fn("<main>", [], main_body)
        return funcs, classes, main_code


def _resolve_nested(code, comp):
    """Resolve any remaining AST-bodied const_fns entries."""
    for i, (params, payload) in enumerate(code.const_fns):
        if isinstance(payload, opcodes_Code):
            continue
        fc = FnCompiler(comp, "<fnexpr>", params)
        sub = fc.compile(payload["body"])
        sub.params = [fc.lidx[p] for p in params]
        code.const_fns[i] = (params, sub)
        _resolve_nested(sub, comp)


def compile_src(src):
    return Compiler().compile_module(src)
