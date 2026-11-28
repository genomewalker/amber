"""Score --logcov-weight arms against the fixed co-assembly baseline.
HQ = CheckM2 completeness > 90 and contamination < 5; MQ = completeness >= 50 and contamination < 10.
A baseline HQ bin is KEPT in an arm if the arm bin holding most of its bp holds >= 50% of its bp and is HQ.
Arm verdict PASS iff every baseline HQ bin is KEPT and arm HQ+MQ >= baseline HQ+MQ, else FAIL.
OVERALL: INCONCLUSIVE if the same-build w0 arm is not PASS (its weighted rows are then not a result), else the
verdict of the remaining arm. TARGET successor (arm bin with most TARGET bp) is reported only, never gated.
Inputs are validated before any verdict: bin_*.fa records need unique nonempty IDs (within and across bins) and
nonempty sequence; contigs shared with the baseline must have identical sequence; QC names must be unique, finite and
exactly the scored FASTA bin names, with an "unbinned" row, if present, dropped from all counts. Any violation exits 2
with INPUT ERROR and no verdict.
usage: score.py BASE_AMBER BASE_QC TARGET ARM=AMBER_DIR=QC [ARM=...]
       score.py --selftest DIR"""
import collections
import hashlib
import math
import os
import sys


class InputError(Exception):
    pass


def bins(d):
    out = {}
    for f in sorted(os.listdir(d)):
        if not (f.startswith("bin_") and f.endswith(".fa")):
            continue
        name, recs, cur = f[:-3], [], None
        for l in open(os.path.join(d, f)):
            l = l.rstrip("\n")
            if l.startswith(">"):
                cid = l[1:].split()[0] if l[1:].split() else ""
                if not cid:
                    raise InputError(f"{d}/{f}: empty contig ID")
                cur = [cid, []]
                recs.append(cur)
            elif cur is None:
                if l.strip():
                    raise InputError(f"{d}/{f}: sequence before first header")
            else:
                cur[1].append(l.strip())
        for cid, parts in recs:
            seq = "".join(parts)
            if not seq:
                raise InputError(f"{d}/{f}: {cid} has no sequence")
            if cid in out:
                raise InputError(f"{d}: duplicate contig ID {cid}")
            out[cid] = (name, len(seq), hashlib.sha1(seq.encode()).hexdigest())
    if not out:
        raise InputError(f"{d}: no bin_*.fa records")
    return out


def qc(p, names):
    try:
        rows = [l.rstrip("\n").split("\t") for l in open(p) if l.strip()]
        h = rows[0]
        i, c, x = h.index("Name"), h.index("Completeness"), h.index("Contamination")
    except (OSError, IndexError, ValueError) as e:
        raise InputError(f"{p}: unreadable QC header ({e})")
    out = {}
    for r in rows[1:]:
        try:
            n, q = r[i], (float(r[c]), float(r[x]))
        except (IndexError, ValueError):
            raise InputError(f"{p}: malformed QC row {r[:3]}")
        if n in out:
            raise InputError(f"{p}: duplicate QC name {n}")
        if not all(math.isfinite(v) for v in q):
            raise InputError(f"{p}: non-finite QC for {n}")
        out[n] = q
    out.pop("unbinned", None)
    if set(out) != names:
        raise InputError(f"{p}: QC names differ from FASTA bins (extra {sorted(set(out) - names)[:5]}, "
                         f"missing {sorted(names - set(out))[:5]})")
    return out


def cls(q):
    return "HQ" if q[0] > 90 and q[1] < 5 else "MQ" if q[0] >= 50 and q[1] < 10 else "LQ"


def score(base_amber, base_qc, target, arms, out=sys.stdout):
    B = bins(base_amber)
    BQ = qc(base_qc, {b for b, _, _ in B.values()})
    arm_in = []
    for spec in arms:
        arm, ad, aq = spec.split("=")
        A = bins(ad)
        for cid, (_, ln, hs) in A.items():
            if cid in B and B[cid][2] != hs:
                raise InputError(f"{arm}: contig {cid} sequence differs from baseline ({B[cid][1]} vs {ln} bp)")
        arm_in.append((arm, A, qc(aq, {b for b, _, _ in A.values()})))
    base_hq = sorted(b for b, q in BQ.items() if cls(q) == "HQ")
    nb = collections.Counter(cls(q) for q in BQ.values())
    base_good = nb["HQ"] + nb["MQ"]
    print(f"baseline\tHQ={nb['HQ']}\tMQ={nb['MQ']}\tHQ+MQ={base_good}", file=out)
    verdict = {}
    for arm, A, AQ in arm_in:
        na = collections.Counter(cls(q) for q in AQ.values())
        lost = []
        for h in base_hq:
            share = collections.Counter()
            tot = 0
            for cid, (b, ln, _) in B.items():
                if b == h:
                    tot += ln
                    if cid in A:
                        share[A[cid][0]] += ln
            best, bp = share.most_common(1)[0] if share else ("unbinned", 0)
            if best not in AQ or bp < 0.5 * tot or cls(AQ[best]) != "HQ":
                lost.append(f"{h}->{best}({bp / tot:.2f},{cls(AQ[best]) if best in AQ else '-'})")
        good = na["HQ"] + na["MQ"]
        verdict[arm] = "PASS" if not lost and good >= base_good else "FAIL"
        t = collections.Counter()
        for cid, (b, ln, _) in B.items():
            if b == target and cid in A:
                t[A[cid][0]] += ln
        succ, sbp = t.most_common(1)[0] if t else ("unbinned", 0)
        sq = AQ.get(succ, ("-", "-"))
        print(f"arm\t{arm}\tHQ={na['HQ']}\tMQ={na['MQ']}\tHQ+MQ={good}\tHQ_lost={len(lost)}\t{','.join(lost) or '-'}"
              f"\t{target}_successor={succ}({sbp} bp {sq[0]}/{sq[1]})\t{verdict[arm]}", file=out)
    ctl = [a for a in verdict if a == "w0"]
    rest = [a for a in verdict if a != "w0"]
    if ctl and verdict["w0"] != "PASS":
        overall = "INCONCLUSIVE"
        print("RUN INCONCLUSIVE: same-build w=0 control fails the gate; weighted rows are not a result", file=out)
    else:
        overall = "PASS" if rest and all(verdict[a] == "PASS" for a in rest) else "FAIL"
    print(f"OVERALL\t{overall}", file=out)
    print("LOGCOV_SCORE DONE", file=out)
    return overall


def selftest(d):
    import io
    os.makedirs(d)

    def mk(name, fasta, qcrows):
        p = os.path.join(d, name)
        os.makedirs(p)
        for b, recs in fasta.items():
            with open(os.path.join(p, b + ".fa"), "w") as f:
                for cid, seq in recs:
                    f.write(f">{cid}\n{seq}\n")
        with open(os.path.join(p, "qc.tsv"), "w") as f:
            f.write("Name\tCompleteness\tContamination\n")
            for r in qcrows:
                f.write("\t".join(map(str, r)) + "\n")
        return p

    A, C = "A" * 100, "C" * 100
    base_fa = {"bin_1": [("c1", A), ("c2", C)], "bin_2": [("c3", A + C)], "bin_3": [("c4", C + A)]}
    base_qc = [("bin_1", 95, 1), ("bin_2", 60, 2), ("bin_3", 20, 1)]
    base = mk("base", base_fa, base_qc)
    cases = {
        "valid": (base_fa, base_qc, "PASS"),
        "lost_mq": (base_fa, [("bin_1", 95, 1), ("bin_2", 40, 2), ("bin_3", 20, 1)], "FAIL"),
        "ghost_qc": (base_fa, [("bin_1", 95, 1), ("bin_2", 40, 2), ("bin_3", 20, 1), ("bin_ghost", 70, 1)], "ERROR"),
        "unbinned_qc": (base_fa, [("bin_1", 95, 1), ("bin_2", 40, 2), ("bin_3", 20, 1), ("unbinned", 70, 1)], "FAIL"),
        "changed_length": ({**base_fa, "bin_1": [("c1", "A"), ("c2", C)]}, base_qc, "ERROR"),
        "duplicate_contig": ({**base_fa, "bin_3": [("c4", C + A), ("c4", C + A)]}, base_qc, "ERROR"),
        "nonfinite_qc": (base_fa, [("bin_1", "inf", 1), ("bin_2", 60, 2), ("bin_3", 20, 1)], "ERROR"),
        "lost_hq": (base_fa, [("bin_1", 85, 1), ("bin_2", 60, 2), ("bin_3", 20, 1)], "FAIL"),
    }
    ok = True
    for name, (fa, rows, want) in cases.items():
        p = mk(name, fa, rows)
        try:
            got = score(base, os.path.join(base, "qc.tsv"), "bin_2", [f"w05={p}={p}/qc.tsv"], io.StringIO())
        except InputError:
            got = "ERROR"
        ok &= got == want
        print(f"selftest\t{name}\twant={want}\tgot={got}")
    bad = mk("w0_fail", base_fa, [("bin_1", 85, 1), ("bin_2", 60, 2), ("bin_3", 20, 1)])
    got = score(base, os.path.join(base, "qc.tsv"), "bin_2",
                [f"w0={bad}={bad}/qc.tsv", f"w05={base}={base}/qc.tsv"], io.StringIO())
    ok &= got == "INCONCLUSIVE"
    print(f"selftest\tfailed_control\twant=INCONCLUSIVE\tgot={got}")
    print("SELFTEST PASS" if ok else "SELFTEST FAIL")
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "--selftest":
        sys.exit(0 if selftest(sys.argv[2]) else 1)
    try:
        score(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
    except (InputError, OSError) as e:
        print(f"INPUT ERROR: {e}")
        sys.exit(2)
