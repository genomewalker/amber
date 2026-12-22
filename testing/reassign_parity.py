"""Test amber reassign. Optional second executable is fragem b03a35e."""
import argparse
import itertools
import subprocess
import tempfile
from pathlib import Path

import pysam


def fixture(path):
    header = {"HD": {"VN": "1.6", "SO": "coordinate"},
              "SQ": [{"SN": c, "LN": 50000} for c in "XAYBZ"],
              "CO": ["Test pruning of @SQ lines"]}
    rows = []

    def add(name, tid, pos, flag=0, mate=-1, mpos=-1, md="30", n=30, qual=30):
        r = pysam.AlignedSegment()
        r.query_name, r.flag, r.reference_id, r.reference_start = name, flag, tid, pos
        r.next_reference_id, r.next_reference_start = mate, mpos
        r.query_sequence = "A" * n
        if qual is not None:
            r.query_qualities = [qual] * n
        r.cigarstring = f"{n}M"
        if mate >= 0:
            r.template_length = 110 if mpos > pos else -110
        if md is not None:
            r.set_tag("MD", md)
        r.set_tags(r.get_tags() + [("ZP", 0.1), ("ZF", "old"), ("ZS", 2),
                                   ("ZU", "old"), ("NM", 0)])
        rows.append(r)
        return r

    add("missing", 0, 5, md=None)
    add("placed", 1, 1, 77, md=None)
    add("untyped", 1, 2, md=30)
    for t, offset in [(1, 0), (3, 256)]:
        add("multi", t, 10, 99+offset, t, 90)
        add("multi", t, 90, 147+offset, t, 10)
        add("only2", t, 91, 147+offset, t, 4)
    add("only2", 1, 4, 99, 1, 91, "0C0C0C0C26")
    add("multi", 3, 7, 321, 3, 67)
    add("discordant", 1, 110, 99, 3, 180)
    add("discordant", 3, 180, 147, 1, 110)
    for q in (30, 20):
        add("repeat", 1, 120, 1, 1, 200, qual=q)
        add("repeat", 1, 200, 129, 1, 120, qual=q)
    add("drop", 2, 1, md="0C0C0C0C26")
    add("exact90", 1, 320, 1024, md="0C0C0C27")
    add("short", 1, 321, md="29", n=29)
    add("qual", 1, 325, 2048, md="30^GC", qual=None).cigarstring = "30M2D"
    add("clip", 1, 335, 512, md="10^AC12").cigarstring = "5S10M2D3I12M"
    add("scrub", 3, 350, 0, 2, 900)
    add("bad-hit", 1, 420)
    add("bad-hit", 3, 420, 256, md="0C0C28", qual=93)
    add("highQ", 1, 440, qual=100)
    with pysam.AlignmentFile(path, "wb", header=header) as f:
        for r in sorted(rows, key=lambda x: (x.reference_id, x.reference_start)):
            f.write(r)
    pysam.index(str(path))


def compare(a, b):
    with pysam.AlignmentFile(a) as left, pysam.AlignmentFile(b) as right:
        assert left.text == right.text
        maximum = 0
        count = 0
        for x, y in itertools.zip_longest(left, right):
            assert x is not None and y is not None
            delta = abs(x.get_tag("ZP") - y.get_tag("ZP"))
            assert delta <= 1e-6, (x, y)
            maximum = max(maximum, delta)
            for tag in ("ZS", "ZF"):
                assert x.get_tag(tag) == y.get_tag(tag)
            x.set_tag("ZP", None)
            y.set_tag("ZP", None)
            assert x.compare(y) == 0, (x.query_name, y.query_name, x.get_tags(), y.get_tags())
            count += 1
        assert count
        print(f"{a.stem}: {count} records, maximum |delta ZP|={maximum}")


def test(folder, amber, rust, real):
    source = folder / "input.bam"
    fixture(source)
    rescue = ["--keep-orphan-mates"]
    custom = rescue + ["--min-length", "1", "--min-identity-pct", "92"]
    cases = [("default", source, []), ("rescue", source, rescue),
             ("custom", source, custom), ("single-thread", source, rescue + ["--threads", "1"])]
    if real:
        cases.append(("sample", real, custom))
    for label, bam, flags in cases:
        out = folder / (label + ".bam")
        cmd = ["reassign", "--bam", bam, *flags, "--out"]
        subprocess.run([amber, *cmd, out], check=True)
        if rust:
            ref = folder / (label + ".ref.bam")
            subprocess.run([rust, *cmd, ref], check=True)
            compare(out, ref)
        if bam != source:
            continue
        with pysam.AlignmentFile(out) as f:
            assert f.references == ("A", "B")
            by_name = {}
            for r in f:
                by_name.setdefault(r.query_name, []).append(r)
                assert [t for t, _ in r.tags][-3:] == (
                    ["ZS", "ZF", "ZU"] if flags else ["ZP", "ZS", "ZF"])
            names = {"multi", "repeat", "qual", "clip", "scrub", "bad-hit", "highQ"}
            if label != "custom":
                names.add("exact90")
            if flags:
                names.update(("only2", "discordant"))
                assert len(by_name["only2"]) == 2 and len(by_name["discordant"]) == 1
                for r in by_name["only2"] + by_name["discordant"]:
                    assert r.get_tag("ZU") == "single-mate" and r.mate_is_unmapped
                    assert not r.is_proper_pair and r.template_length == 0
                    assert r.next_reference_id == r.next_reference_start == -1
                assert by_name["discordant"][0].is_read1
            if label == "custom":
                names.add("short")
            assert set(by_name) == names, set(by_name) ^ names
            assert len(by_name["multi"]) == len(by_name["repeat"]) == 4
            assert len(by_name["bad-hit"]) == 1
            assert abs(by_name["bad-hit"][0].get_tag("ZP") - .999) < 1e-6
            assert by_name["scrub"][0].next_reference_id == -1
            assert by_name["scrub"][0].template_length == 110
            for r, s in (by_name["multi"][:2], by_name["multi"][2:]):
                assert r.get_tag("ZP") == s.get_tag("ZP")
                assert r.get_tag("ZF") == s.get_tag("ZF") == 2*r.get_tag("ZS")
    compare(folder / "single-thread.bam", folder / "rescue.bam")
    dest = folder / "invalid.bam"
    before = source.read_bytes()
    for flags in (["--min-length", "50001"], ["--max-length", "50001"],
                  ["--min-identity-pct", "nan"], ["--min-identity-pct", "101"],
                  ["--min-length", "100"], ["--threads", "0"], []):
        target = dest if flags else source
        status = subprocess.run([amber, "reassign", "--bam", source, "--out", target, *flags])
        assert status.returncode == 1 and not dest.exists()
    assert before == source.read_bytes()
    Path(str(source) + ".bai").unlink()
    status = subprocess.run([amber, "reassign", "--bam", source, "--out", dest])
    assert status.returncode == 1 and not dest.exists()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("amber")
    parser.add_argument("fragem", nargs="?")
    parser.add_argument("--sample", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        test(Path(work), args.amber, args.fragem, args.sample)
