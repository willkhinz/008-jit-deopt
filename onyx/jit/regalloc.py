"""Linear-scan register allocation over a linear trace.

Target "machine" is a CPython function frame: the k hottest values live in
registers r0..r{k-1} (plain locals); overflow values spill to secondary
locals t0..tN. The allocator is a genuine interval-based linear scan with
furthest-end spilling; phi (loop-carried) values are pinned to registers
first because they dominate every iteration.
"""

K_REGS = 16


class _Iv:
    __slots__ = ("sv", "start", "end", "loc", "phi")

    def __init__(self, sv, start):
        self.sv = sv
        self.start = start
        self.end = start
        self.loc = None
        self.phi = False


def allocate(trace, k=K_REGS):
    """Return (alloc_map vid->'rN'|'tN', spill_count)."""
    intervals = {}

    def touch(sv, pos):
        if sv is None or sv.kind == "const":
            return
        iv = intervals.get(id(sv))
        if iv is None:
            iv = _Iv(sv, pos)
            intervals[id(sv)] = iv
        else:
            iv.start = min(iv.start, pos)

    def extend(sv, pos):
        if sv is None or sv.kind == "const":
            return
        iv = intervals.get(id(sv))
        if iv is None:
            iv = _Iv(sv, pos)
            intervals[id(sv)] = iv
        iv.end = max(iv.end, pos)

    for i, ins in enumerate(trace.ins):
        for a in ins.args:
            extend(a, i)
        if ins.op == "loopback":
            for p in ins.aux.values():
                touch(p.back, i)
                extend(p.back, i)
                touch(p.entry, 0)          # live from loop head
                extend(p.entry, i)
        elif ins.out is not None:
            touch(ins.out, i)
            extend(ins.out, i)
        if getattr(ins, "out_lid", None) is not None:
            touch(ins.out_lid, i)
            extend(ins.out_lid, i)

    # pin loop phis: live across the entire loop body
    n_ins = len(trace.ins)
    seen_phi = set()
    for ins in trace.ins:
        if ins.op == "loopback":
            for p in ins.aux.values():
                if id(p) not in seen_phi:
                    seen_phi.add(id(p))
                    iv = intervals.get(id(p))
                    if iv is None:
                        iv = _Iv(p, 0)
                        intervals[id(p)] = iv
                    iv.phi = True
                    iv.start = 0
                    iv.end = n_ins
    items = sorted(intervals.values(), key=lambda iv: iv.start)
    for iv in items:
        iv.phi = iv.sv.kind == "phi" or getattr(iv, "phi", False)
    items.sort(key=lambda iv: (not iv.phi, iv.start))

    alloc_map = {}
    free = list(range(k))
    active = []
    n_spill = 0

    def release(loc):
        if loc.startswith("r"):
            free.append(int(loc[1:]))
            free.sort()

    for iv in items:
        still = []
        for av in active:
            if av.end < iv.start:
                release(av.loc)
            else:
                still.append(av)
        active = still

        if free:
            r = free.pop()
            loc = f"r{r}"
            iv.loc = loc
        else:
            victim = None
            for av in active:
                if not av.phi and (victim is None or av.end > victim.end):
                    victim = av
            if victim is not None and victim.end > iv.end:
                # steal victim register, spill victim
                loc = victim.loc
                vnew = f"t{n_spill}"
                n_spill += 1
                victim.loc = vnew
                alloc_map[id(victim.sv)] = vnew
                iv.loc = loc
            else:
                loc = f"t{n_spill}"
                n_spill += 1
                iv.loc = loc
        alloc_map[id(iv.sv)] = loc
        active.append(iv)

    vid_map = {iv.sv.vid: iv.loc for iv in intervals.values()}
    return alloc_map, vid_map, n_spill
