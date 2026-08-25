"""Post-allocation validation: bail out of compilation (stay interpreted)
when the trace references values without registers. Correctness first."""

def check_mapped(trace, am):
    for ins in trace.ins:
        for a in ins.args:
            if a is not None and a.kind != "const" and id(a) not in am:
                return False
        ol = getattr(ins, "out_lid", None)
        if ol is not None and id(ol) not in am:
            return False
        if ins.op == "loopback":
            for p in ins.aux.values():
                for c in (p.entry, p.back):
                    if c.kind != "const" and id(c) not in am:
                        return False
    if getattr(trace, "ret_sv", None) is not None and \
            trace.ret_sv.kind != "const" and id(trace.ret_sv) not in am:
        return False
    return True
