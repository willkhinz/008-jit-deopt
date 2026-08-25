"""AST + recursive-descent parser for Onyx."""
from .lexer import lex


class Node:
    __slots__ = ("line",)


def _n(line, **kw):
    d = {"line": line}
    d.update(kw)
    return d


class Parser:
    def __init__(self, src):
        self.toks = lex(src)
        self.i = 0

    def peek(self, k=0):
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def next(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def expect(self, kind):
        t = self.next()
        if t.kind != kind:
            raise SyntaxError(f"line {t.line}: expected {kind}, got {t.kind} {t.val!r}")
        return t

    def accept(self, kind):
        if self.peek().kind == kind:
            return self.next()
        return None

    # ---- module ----
    def parse_module(self):
        defs = []
        classes = []
        globals_ = []
        while self.peek().kind != "EOF":
            t = self.peek()
            if t.kind == "def":
                defs.append(self.parse_def())
            elif t.kind == "class":
                classes.append(self.parse_class())
            elif t.kind in ("var", "ID"):
                globals_.append(self.parse_stmt())
            else:
                raise SyntaxError(f"line {t.line}: unexpected {t.val!r} at top level")
        return _n(0, defs=defs, classes=classes, globals=globals_)

    def parse_def(self):
        self.expect("def")
        name = self.expect("ID").val
        params = self.parse_params()
        body = self.parse_block()
        return _n(body[0]["line"] if body else 0, name=name, params=params, body=body)

    def parse_params(self):
        self.expect("(")
        ps = []
        while self.peek().kind != ")":
            ps.append(self.expect("ID").val)
            if not self.accept(","):
                break
        self.expect(")")
        return ps

    def parse_class(self):
        self.expect("class")
        name = self.expect("ID").val
        self.expect("{")
        methods = []
        while self.peek().kind != "}":
            self.expect("def")
            mname = self.expect("ID").val
            params = self.parse_params()
            body = self.parse_block()
            methods.append(_n(0, name=mname, params=["self"] + params, body=body))
        self.expect("}")
        return _n(0, name=name, methods=methods)

    def parse_block(self):
        self.expect("{")
        stmts = []
        while self.peek().kind != "}":
            stmts.append(self.parse_stmt())
        self.expect("}")
        return stmts

    # ---- statements ----
    def parse_stmt(self):
        t = self.peek()
        ln = t.line
        if t.kind == "{":
            return _n(ln, kind="block", body=self.parse_block())
        if t.kind == "var":
            self.next()
            name = self.expect("ID").val
            e = None
            if self.accept("="):
                e = self.parse_expr()
            self.accept(";")
            return _n(ln, kind="var", name=name, expr=e)
        if t.kind == "if":
            self.next()
            cond = self.parse_expr()
            then = self.parse_block()
            orelse = []
            if self.accept("else"):
                if self.peek().kind == "if":
                    orelse = [self.parse_stmt()]
                else:
                    orelse = self.parse_block()
            return _n(ln, kind="if", cond=cond, then=then, orelse=orelse)
        if t.kind == "while":
            self.next()
            cond = self.parse_expr()
            body = self.parse_block()
            return _n(ln, kind="while", cond=cond, body=body)
        if t.kind == "for":
            self.next()
            var = self.expect("ID").val
            self.expect("in")
            it = self.parse_expr()
            body = self.parse_block()
            return _n(ln, kind="for", var=var, iter=it, body=body)
        if t.kind == "return":
            self.next()
            e = None
            if self.peek().kind not in ("}", ";"):
                e = self.parse_expr()
            self.accept(";")
            return _n(ln, kind="return", expr=e)
        if t.kind == "throw":
            self.next()
            e = self.parse_expr()
            self.accept(";")
            return _n(ln, kind="throw", expr=e)
        if t.kind == "try":
            self.next()
            body = self.parse_block()
            cvar, cbody = None, []
            if self.accept("catch"):
                if self.accept("("):
                    cvar = self.expect("ID").val
                    self.expect(")")
                else:
                    cvar = self.expect("ID").val
                cbody = self.parse_block()
            fbody = []
            if self.accept("finally"):
                fbody = self.parse_block()
            return _n(ln, kind="try", body=body, catch_var=cvar,
                      catch_body=cbody, finally_body=fbody)
        if t.kind == ";":
            self.next()
            return _n(ln, kind="nop")
        # expression or assignment
        e = self.parse_expr()
        nt = self.peek()
        if nt.kind == "=":
            self.next()
            rhs = self.parse_expr()
            self.accept(";")
            if e["kind"] not in ("name", "getattr", "index"):
                raise SyntaxError(f"line {ln}: bad assignment target")
            return _n(ln, kind="assign", target=e, expr=rhs)
        if nt.kind in ("+", "-", "*", "/", "%"):
            # compound assign
            op = self.next().kind
            rhs = self.parse_expr()
            self.accept(";")
            if e["kind"] not in ("name", "getattr", "index"):
                raise SyntaxError(f"line {ln}: bad assignment target")
            return _n(ln, kind="assign", target=e,
                      expr=_n(ln, kind="bin", op=op, l=e, r=rhs))
        self.accept(";")
        return _n(ln, kind="exprstmt", expr=e)

    # ---- expressions (precedence climbing) ----
    def parse_expr(self):
        return self.parse_or()

    def parse_or(self):
        l = self.parse_and()
        while self.peek().kind == "or":
            ln = self.next().line
            r = self.parse_and()
            l = _n(ln, kind="bin", op="or", l=l, r=r)
        return l

    def parse_and(self):
        l = self.parse_not()
        while self.peek().kind == "and":
            ln = self.next().line
            r = self.parse_not()
            l = _n(ln, kind="bin", op="and", l=l, r=r)
        return l

    def parse_not(self):
        if self.peek().kind == "not":
            ln = self.next().line
            return _n(ln, kind="un", op="not", e=self.parse_not())
        return self.parse_cmp()

    def parse_cmp(self):
        l = self.parse_add()
        while self.peek().kind in ("==", "!=", "<", "<=", ">", ">=", "is"):
            t = self.next()
            ln = t.line
            op = "is" if t.kind == "is" else t.kind
            r = self.parse_add()
            l = _n(ln, kind="bin", op=op, l=l, r=r)
        return l

    def parse_add(self):
        l = self.parse_mul()
        while self.peek().kind in ("+", "-"):
            t = self.next()
            r = self.parse_mul()
            l = _n(t.line, kind="bin", op=t.kind, l=l, r=r)
        return l

    def parse_mul(self):
        l = self.parse_unary()
        while self.peek().kind in ("*", "/", "%"):
            t = self.next()
            r = self.parse_unary()
            l = _n(t.line, kind="bin", op=t.kind, l=l, r=r)
        return l

    def parse_unary(self):
        if self.peek().kind == "-":
            ln = self.next().line
            return _n(ln, kind="un", op="-", e=self.parse_unary())
        return self.parse_postfix()

    def parse_postfix(self):
        e = self.parse_primary()
        while True:
            t = self.peek()
            if t.kind == ".":
                self.next()
                name = self.expect("ID").val
                if self.peek().kind == "(":
                    args = self.parse_args()
                    e = _n(t.line, kind="mcall", obj=e, name=name, args=args)
                else:
                    e = _n(t.line, kind="getattr", obj=e, name=name)
            elif t.kind == "(":
                args = self.parse_args()
                if e["kind"] != "name":
                    raise SyntaxError(f"line {t.line}: only named calls supported")
                e = _n(t.line, kind="call", name=e["name"], args=args)
            elif t.kind == "[":
                self.next()
                idx = self.parse_expr()
                self.expect("]")
                e = _n(t.line, kind="index", obj=e, idx=idx)
            else:
                return e

    def parse_args(self):
        self.expect("(")
        args = []
        while self.peek().kind != ")":
            args.append(self.parse_expr())
            if not self.accept(","):
                break
        self.expect(")")
        return args

    def parse_primary(self):
        t = self.next()
        ln = t.line
        if t.kind == "INT":
            return _n(ln, kind="num", val=t.val)
        if t.kind == "FLOAT":
            return _n(ln, kind="num", val=t.val)
        if t.kind == "STR":
            return _n(ln, kind="str", val=t.val)
        if t.kind == "true":
            return _n(ln, kind="bool", val=True)
        if t.kind == "false":
            return _n(ln, kind="bool", val=False)
        if t.kind == "nil":
            return _n(ln, kind="nil")
        if t.kind == "ID":
            return _n(ln, kind="name", name=t.val)
        if t.kind == "new":
            cname = self.expect("ID").val
            args = self.parse_args()
            return _n(ln, kind="new", cls=cname, args=args)
        if t.kind == "fn":
            params = self.parse_params()
            body = self.parse_block()
            return _n(ln, kind="fnexpr", params=params, body=body)
        if t.kind == "(":
            e = self.parse_expr()
            self.expect(")")
            return e
        if t.kind == "[":
            items = []
            while self.peek().kind != "]":
                items.append(self.parse_expr())
                if not self.accept(","):
                    break
            self.expect("]")
            return _n(ln, kind="listlit", items=items)
        raise SyntaxError(f"line {ln}: unexpected token {t.val!r}")


def parse(src):
    return Parser(src).parse_module()
