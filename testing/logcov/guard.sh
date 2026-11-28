# help_ok BINARY OUT: BINARY's `bin --help` must exit 0 and list --logcov-weight (both required).
help_ok() { "$1" bin --help > "$2" 2>&1 && grep -q -- "--logcov-weight" "$2"; }
