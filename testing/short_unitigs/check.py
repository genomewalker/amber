"""Check placement from core membership, with no emitted bins as input."""
import csv
import hashlib
import pathlib
import random
import subprocess
import sys
import tempfile

driver = pathlib.Path(sys.argv[1]).resolve()
rng = random.Random(42)
def sequence(n):
    return ''.join(rng.choices('ACGT', k=n))

with tempfile.TemporaryDirectory() as tmp:
    p = pathlib.Path(tmp)
    (p / 'core.fa').write_text('>core\n' + sequence(200000) + '\n')
    (p / 'core.tsv').write_text('core\t0\n')
    ids = ['a', 'b', 'c', 'shared', 'duplicate', 'duplicate_rc', 'ambiguous', 'outside', 'lowspan']
    seqs = {k: sequence(800) for k in ids}
    seqs['duplicate_rc'] = seqs['duplicate'].translate(str.maketrans('ACGT', 'TGCA'))[::-1]
    (p / 'short.fa').write_text(''.join(f'>{k}\n{v}\n' for k,v in seqs.items()))
    (p / 'labels').write_text('reference_id\tlength\tbin\nr\t300000\tA\ns\t300000\tB\nother\t300000\t.\n')
    def hit(q, ql, ref, pos, span, start=0, strand='+'):
        return '\t'.join(map(str,[q,ql,start,start+span,strand,ref,300000,pos,pos+span,span,span,60,'tp:A:P',f'cg:Z:{span}M']))+'\n'
    # Partial core alignment protects occupied reference sequence independently
    # of the full-query span needed to match a core cluster.
    (p / 'core.paf').write_text(hit('core',200000,'r',0,200000) + hit('core',200000,'r',250000,800))
    lines = [hit('a',800,'r',200000,800),hit('b',800,'r',200000,800),
             hit('c',800,'r',200640,800,strand='-'),
             hit('shared',800,'r',250000,800),
             hit('duplicate',800,'r',260000,800),hit('duplicate_rc',800,'r',265000,800),
             hit('ambiguous',800,'r',270000,800),hit('ambiguous',800,'s',270000,800),
             hit('outside',800,'other',280000,800),hit('lowspan',800,'r',290000,700)]
    (p / 'short.paf').write_text(''.join(reversed(lines)))
    files = {'core_fasta':'core.fa','unitigs':'short.fa','core_paf':'core.paf',
             'unitig_paf':'short.paf','reference_labels':'labels'}
    def manifest():
        text = 'AMBER_SHORT_UNITIGS_V1\n'
        for key,name in files.items():
            text += f'{key}\t{hashlib.sha256((p/name).read_bytes()).hexdigest()}\t{name}\n'
        (p/'manifest').write_text(text)
    cmd = [driver,p/'manifest',p/'core.fa',p/'core.tsv',p/'result']
    manifest()
    subprocess.run(cmd, check=True)
    records = list(csv.DictReader((p/'result/auxiliary_membership.tsv').open(),delimiter='\t'))
    assert [(r['raw_short'],r['coverage'],r['novel_ref_bp']) for r in records] == [('a','NA','800'),('c','NA','640')]
    # An unbound file cannot silently inherit another manifest's provenance.
    (p/'short.paf').write_text(''.join(lines))
    run = subprocess.run(cmd, capture_output=True)
    assert run.returncode != 0 and b'checksum mismatch' in run.stderr
    # Bound input identity alone cannot validate a PAF query or its CIGAR.
    (p/'short.paf').write_text(hit('unknown',800,'r',200000,800))
    manifest()
    run = subprocess.run(cmd, capture_output=True)
    assert run.returncode != 0 and b'unbound PAF' in run.stderr
    (p/'short.paf').write_text(hit('a',800,'r',200000,800).replace('800M','799M'))
    manifest()
    run = subprocess.run(cmd, capture_output=True)
    assert run.returncode != 0 and b'cg disagrees' in run.stderr
print('PASS: independent core membership, reciprocal matching, novel intervals, duplicates, orientation, conflicts, ties, binding and CIGAR validation')
