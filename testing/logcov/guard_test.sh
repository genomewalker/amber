#!/bin/bash
# guard_test.sh DIR: help_ok must reject a producer that prints the flag and exits 7, reject one that exits 0 without
# the flag, and accept one that exits 0 with it. Prints GUARD_TEST PASS or GUARD_TEST FAIL.
set -u
D=$1; mkdir "$D" || exit 2
source "$(dirname "$0")/guard.sh"
printf '#!/bin/bash\necho "  --logcov-weight W"\nexit 7\n' > "$D/exit7"
printf '#!/bin/bash\necho "  --other"\nexit 0\n' > "$D/noflag"
printf '#!/bin/bash\necho "  --logcov-weight W"\nexit 0\n' > "$D/good"
chmod +x "$D/exit7" "$D/noflag" "$D/good"
ok=1
help_ok "$D/exit7" "$D/h1" && ok=0
help_ok "$D/noflag" "$D/h2" && ok=0
help_ok "$D/good" "$D/h3" || ok=0
[ $ok = 1 ] && echo "GUARD_TEST PASS" || { echo "GUARD_TEST FAIL"; exit 1; }
