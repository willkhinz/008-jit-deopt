"""Lexer for the Onyx language."""
KEYWORDS = {
    "def", "class", "var", "return", "if", "else", "while", "for", "in",
    "try", "catch", "finally", "throw", "and", "or", "not", "nil",
    "true", "false", "new", "is", "fn",
}
SYMBOLS = [
    "==", "!=", "<=", ">=", "//", "+", "-", "*", "/", "%", "<", ">",
    "=", "(", ")", "{", "}", "[", "]", ",", ".", ";", ":",
]


class Tok:
    __slots__ = ("kind", "val", "line")

    def __init__(self, kind, val, line):
        self.kind = kind
        self.val = val
        self.line = line

    def __repr__(self):
        return f"Tok({self.kind},{self.val!r},l{self.line})"


class LexError(Exception):
    pass


def lex(src):
    toks = []
    i, n, line = 0, len(src), 1
    while i < n:
        c = src[i]
        if c == "\n":
            line += 1
            i += 1
            continue
        if c in " \t\r":
            i += 1
            continue
        if src.startswith("//", i):
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c.isdigit():
            j = i
            isf = False
            while j < n and (src[j].isdigit() or src[j] == "."):
                if src[j] == ".":
                    if isf:
                        break
                    if j + 1 < n and src[j + 1].isdigit():
                        isf = True
                    else:
                        break
                j += 1
            text = src[i:j]
            toks.append(Tok("FLOAT" if isf else "INT",
                            float(text) if isf else int(text), line))
            i = j
            continue
        if c.isalpha() or c == "_":
            j = i
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            word = src[i:j]
            if word in KEYWORDS:
                toks.append(Tok(word, word, line))
            else:
                toks.append(Tok("ID", word, line))
            i = j
            continue
        if c == '"' or c == "'":
            q = c
            j = i + 1
            buf = []
            while j < n and src[j] != q:
                if src[j] == "\\" and j + 1 < n:
                    esc = src[j + 1]
                    buf.append({"n": "\n", "t": "\t"}.get(esc, esc))
                    j += 2
                else:
                    if src[j] == "\n":
                        line += 1
                    buf.append(src[j])
                    j += 1
            if j >= n:
                raise LexError(f"unterminated string at line {line}")
            toks.append(Tok("STR", "".join(buf), line))
            i = j + 1
            continue
        for s in SYMBOLS:
            if src.startswith(s, i):
                toks.append(Tok(s, s, line))
                i += len(s)
                break
        else:
            raise LexError(f"unexpected char {c!r} at line {line}")
    toks.append(Tok("EOF", None, line))
    return toks
