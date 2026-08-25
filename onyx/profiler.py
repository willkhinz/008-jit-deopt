"""Profiling counters + tiering thresholds + speculation site policy."""

from collections import defaultdict


class Profiler:
    def __init__(self, func_threshold=40, osr_threshold=200):
        self.func_calls = defaultdict(int)          # (codename) -> count
        self.loop_backedges = defaultdict(int)      # (codename, loop_id) -> n
        self.site_seen = defaultdict(lambda: [0, 0])  # site -> [succ, fail]
        self.func_threshold = func_threshold
        self.osr_threshold = osr_threshold

    def count_call(self, frame, pc, site):
        pass

    def count_func(self, codename):
        self.func_calls[codename] += 1

    def count_backedge(self, frame, loop_id, site):
        self.loop_backedges[(frame.code.name, loop_id)] += 1

    def hot_func(self, name):
        return self.func_calls[name] >= self.func_threshold

    def hot_loop(self, codename, loop_id):
        return self.loop_backedges[(codename, loop_id)] >= self.osr_threshold


class SitePolicy:
    """Per-site speculation policy: a site that deopts more than
    `poison_after` times is poisoned and later compilations emit generic
    (unspeculated) code for it. Functions that deopt too often get blacklisted
    back to the interpreter so pathological speculation failure degrades to
    interpreter-level speed rather than collapsing."""

    def __init__(self, poison_after=2, blacklist_after=10):
        self.poison_after = poison_after
        self.blacklist_after = blacklist_after
        self.failures = defaultdict(int)
        self.blacklist = set()
        self.func_fail = defaultdict(int)

    def is_poisoned(self, key):
        return self.failures[key] > self.poison_after

    def note_failure(self, key, func_name=None):
        self.failures[tuple(key)] += 1
        if func_name:
            self.func_fail[func_name] += 1
            if self.func_fail[func_name] > self.blacklist_after:
                self.blacklist.add(func_name)

    def is_blacklisted(self, func_name):
        return func_name in self.blacklist
