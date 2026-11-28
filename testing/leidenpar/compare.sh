# same_as_base RUN_DIR MANIFEST BASE_BINS: 0 iff MANIFEST is nonempty and every line is "<64 hex>  <path>", the
# checker ($SHA256SUM, default sha256sum) run with -c in RUN_DIR exits 0, and RUN_DIR/amber's bin_*.fa names equal
# BASE_BINS (one name per line, ls order). The checker's output goes to RUN_DIR/compare.txt.
same_as_base() {
  local d=$1 m=$2 b=$3 rc
  [ -s "$m" ] && [ -s "$b" ] || return 1
  m=$(realpath "$m") b=$(realpath "$b")
  grep -qvE '^[0-9a-f]{64}  [^ ].*$' "$m" && return 1
  (cd "$d" && ${SHA256SUM:-sha256sum} -c "$m" > compare.txt 2>&1); rc=$?
  [ $rc = 0 ] || return 1
  (cd "$d/amber" && ls bin_*.fa) | cmp -s - "$b"
}
