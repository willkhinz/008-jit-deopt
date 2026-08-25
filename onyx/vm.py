"""Program loading + one-shot run helpers."""
from .compiler import Compiler
from .interp import Interp, World
from .errors import LimitExceeded


def build_world(src):
    funcs, classes, main_code = Compiler().compile_module(src)
    w = World()
    w.load(funcs, classes, main_code)
    return w


def run_src(src, record_events=False, step_cap=50_000_000, jit=None,
            profiler=None):
    w = build_world(src)
    it = Interp(w, record_events=record_events, step_cap=step_cap,
                profiler=profiler)
    if jit is not None:
        it.jit = jit
        jit.attach(it)
    it.run()
    return it


def fmt_out(it):
    return "\n".join(it.out)
