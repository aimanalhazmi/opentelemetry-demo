#!/usr/bin/env bash
# Switch the live fraud detector. Usage: ./switch-detector.sh rule|ml|llm|agent
set -euo pipefail
d="${1:?usage: ./switch-detector.sh rule|ml|llm|agent}"
case "$d" in rule|ml|llm|agent) ;; *) echo "invalid: $d"; exit 1;; esac
python3 - "$d" <<'PY'
import re, sys
d = sys.argv[1]
f = "src/flagd/demo.flagd.json"
s = open(f).read()
s = re.sub(r'("fraudDetector":\s*\{[^}]*?"defaultVariant":\s*")[a-z]+(")',
           lambda m: m.group(1) + d + m.group(2), s, count=1, flags=re.S)
open(f, "w").write(s)
print(f"fraudDetector -> {d}")
PY
echo "flagd hot-reloads the file; next order routes to '$d'."
