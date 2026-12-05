#!/usr/bin/env python3
"""Summarize the engram-dedup-prefetch A/B arms: prefill medians, decode/multi, short TTFT, gates.

  python3 -I runs/perf/engram-dedup-prefetch/summarize.py runs/perf/engram-dedup-prefetch
"""
import json
import os
import sys

D = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))


def load(arm, name):
    p = os.path.join(D, arm, name)
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    arms = [a for a in ("off", "dedup", "prefetch", "fast", "off2") if os.path.isdir(os.path.join(D, a))]
    print(f"{'arm':9} {'salt':22} {'8K':>7} {'32K':>7} {'64K':>7} {'128K':>7}  {'ttft64':>7} {'ttft100':>7} {'ttft128':>7}  {'dec':>6} {'m1':>6} {'m2':>6} {'m4':>6}")
    for a in arms:
        p = load(a, "prefill.json")
        s = p["summary"] if p else {}
        t = load(a, "ttft.json")
        ts = t["summary"] if t else {}
        d = load(a, "decode.json")
        ds = d["summary"] if d else {}
        f = lambda k, w=7: (f"{s[k]:>{w}.1f}" if k in s else " " * (w - 1) + "-")
        g = lambda k: (f"{ts[k] * 1000:7.0f}" if k in ts else "      -")
        h = lambda k: (f"{ds[k]:6.1f}" if k in ds else "     -")
        print(f"{a:9} {p['salt'][:22] if p else '-':22} {f('prefill.8192.tok_s')} {f('prefill.32768.tok_s')} {f('prefill.65536.tok_s')} {f('prefill.131072.tok_s')}  "
              f"{g('prefill.64.ttft_s')} {g('prefill.100.ttft_s')} {g('prefill.128.ttft_s')}  "
              f"{h('decode.tok_s')} {h('multi.1.aggregate_tok_s')} {h('multi.2.aggregate_tok_s')} {h('multi.4.aggregate_tok_s')}")
    print()
    for a in arms:
        p = load(a, "prefill.json")
        if not p:
            continue
        worst = max((r["cached_tokens"] or 0) for r in p["runs"] if r.get("suite") == "prefill") if p.get("runs") else 0
        gates = []
        for name, label in (("validate.log", "validate"), ("toolcheck.log", "toolcheck"), ("needle.json", "needle")):
            q = load(a, name) if name.endswith(".json") else None
            if name.endswith(".json") and q is not None:
                gates.append(f"needle {q['summary'].get('needle.131072.correct')}")
            elif os.path.exists(os.path.join(D, a, name)):
                tail = open(os.path.join(D, a, name)).read().strip().splitlines()[-1:]
                gates.append(f"{label} {tail[0] if tail else '?'}")
        print(f"{a:9} cached max {worst}  " + ("  ".join(gates) if gates else "(lean arm: no quality gates)"))


if __name__ == "__main__":
    main()
