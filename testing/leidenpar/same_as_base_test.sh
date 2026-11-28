#!/bin/bash
# same_as_base_test.sh DIR: same_as_base must accept an identical run and reject a changed file, a missing file, an extra
# bin, a missing manifest, a malformed manifest and a checker that prints OK but exits 7. Prints COMPARE_TEST PASS|FAIL.
set -u
D=$1; mkdir "$D" || exit 2
source "$(dirname "$0")/compare.sh"
mkdir -p "$D/base/amber" "$D/base/dump"
echo a > "$D/base/amber/bin_0.fa"; echo b > "$D/base/dump/s3.tsv"
(cd "$D/base" && sha256sum amber/bin_0.fa dump/s3.tsv) > "$D/m.sha"
(cd "$D/base/amber" && ls bin_*.fa) > "$D/bins.txt"
mk() { cp -r "$D/base" "$D/$1"; }
printf '#!/bin/bash\necho "dump/s3.tsv: OK"\nexit 7\n' > "$D/exit7"; chmod +x "$D/exit7"
mk same; mk changed; echo x > "$D/changed/dump/s3.tsv"; mk missing; rm "$D/missing/dump/s3.tsv"
mk extra; echo c > "$D/extra/amber/bin_1.fa"
printf 'not a manifest line\n' > "$D/bad.sha"
ok=1
same_as_base "$D/same" "$D/m.sha" "$D/bins.txt" || ok=0
same_as_base "$D/changed" "$D/m.sha" "$D/bins.txt" && ok=0
same_as_base "$D/missing" "$D/m.sha" "$D/bins.txt" && ok=0
same_as_base "$D/extra" "$D/m.sha" "$D/bins.txt" && ok=0
same_as_base "$D/same" "$D/none.sha" "$D/bins.txt" && ok=0
same_as_base "$D/same" "$D/bad.sha" "$D/bins.txt" && ok=0
SHA256SUM="$D/exit7" same_as_base "$D/same" "$D/m.sha" "$D/bins.txt" && ok=0
[ $ok = 1 ] && echo "COMPARE_TEST PASS" || { echo "COMPARE_TEST FAIL"; exit 1; }
