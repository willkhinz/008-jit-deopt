"""Runtime values, shapes (hidden classes), and classes for Onyx."""


class Shape:
    __slots__ = ("sid", "cls", "keys", "index", "transitions", "version")

    def __init__(self, sid, cls, keys):
        self.sid = sid
        self.cls = cls
        self.keys = keys                # tuple of field names in layout order
        self.index = {k: i for i, k in enumerate(keys)}
        self.transitions = {}           # field name -> Shape
        self.version = 0

    def add_field(self, name, shape_table):
        t = self.transitions.get(name)
        if t is None:
            t = shape_table.get_shape(self.cls, self.keys + (name,))
            self.transitions[name] = t
        return t


class Klass:
    __slots__ = ("name", "methods", "root_shape", "version", "method_version")

    def __init__(self, name):
        self.name = name
        self.methods = {}               # name -> VClosure
        self.root_shape = None          # set by runtime
        self.version = 0
        self.method_version = 0

    def rebind_method(self, name, closure):
        self.methods[name] = closure
        self.method_version += 1


class VObject:
    __slots__ = ("slots", "shape", "lid")

    def __init__(self, slots, shape, lid):
        self.slots = slots              # list aligned with shape.keys
        self.shape = shape
        self.lid = lid

    def get(self, name, site):
        idx = self.shape.index.get(name)
        if idx is None:
            return None, False
        return self.slots[idx], True

    def set(self, name, value, shape_table):
        idx = self.shape.index.get(name)
        if idx is None:
            ns = self.shape.add_field(name, shape_table)
            self.slots.append(value)
            self.shape = ns
        else:
            self.slots[idx] = value


class VClosure:
    __slots__ = ("code", "captures", "name")

    def __init__(self, code, captures, name):
        self.code = code                # Code object
        self.captures = captures        # tuple of captured values
        self.name = name

    def __repr__(self):
        return f"<fn {self.name}>"


class VArray:
    """Boxed array value (distinct from Python list only conceptually; we use
    Python list directly but wrap for identity semantics in `is`)."""
    __slots__ = ("items", "lid")

    def __init__(self, items, lid):
        self.items = items
        self.lid = lid


def is_num(v):
    return type(v) is int or type(v) is float


def truthy(v):
    if v is None:
        return False
    t = type(v)
    if t is bool:
        return v
    if t is int:
        return v != 0
    if t is float:
        return v != 0.0
    if t is str:
        return len(v) > 0
    if t is list:
        return len(v) > 0
    if t is VArray:
        return len(v.items) > 0
    return True                      # objects/closures always true


def eq(a, b):
    ta, tb = type(a), type(b)
    if ta is bool or tb is bool:
        return a is b
    if ta is int and tb is int:
        return a == b
    if is_num(a) and is_num(b):
        return a == b
    if ta is str and tb is str:
        return a == b
    if a is None or b is None:
        return a is b
    if ta is list and tb is list:
        if len(a) != len(b):
            return False
        return all(eq(x, y) for x, y in zip(a, b))
    if ta is VArray and tb is VArray:
        return eq(a.items, b.items)
    # objects / closures: identity
    return a is b


def fmt(v, seen=None):
    if v is None:
        return "nil"
    t = type(v)
    if t is bool:
        return "true" if v else "false"
    if t is int:
        return str(v)
    if t is float:
        return repr(v)
    if t is str:
        return v
    if t is list:
        if seen is None:
            seen = set()
        if id(v) in seen:
            return "[...]"
        seen.add(id(v))
        return "[" + ", ".join(fmt(x, seen) for x in v) + "]"
    if t is VArray:
        return fmt(v.items, seen)
    if t is VObject:
        return f"<{v.shape.cls.name}#{v.lid}>"
    if t is VClosure:
        return f"<fn {v.name}>"
    if isinstance(v, (ExcWrap, RetWrap)):
        return "<internal>"
    return str(v)
