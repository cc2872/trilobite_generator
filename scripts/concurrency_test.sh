#!/usr/bin/env bash
# Run INSIDE/against the :8081 test container (the concurrent-builds branch). Fires several DISTINCT animals at once
# (distinct keys => real concurrent builds, not single-flight) and times them. If builds run concurrently, the wall
# time is ~one build, not the sum. Watch memory in another shell with:  docker stats <container>
BASE="${1:-http://127.0.0.1:8081}"
PRESETS="agnostida asaphida corynexochida harpetida redlichiida odontopleurida"
echo "firing: $PRESETS  at $BASE"
start=$(date +%s)
for p in $PRESETS; do
  ( curl -s -X POST -H "content-type: application/json" -d '{}' "$BASE/api/drawing/$p/build" -o "/tmp/cc_$p.json" \
      -w "  $p: %{time_total}s http=%{http_code}\n" ) &
done
wait
echo "ALL finished in $(( $(date +%s) - start ))s wall"
for p in $PRESETS; do
  n=$(grep -o '"name"' "/tmp/cc_$p.json" 2>/dev/null | wc -l); err=$(grep -o '"error"[^,]*' "/tmp/cc_$p.json" 2>/dev/null | head -1)
  echo "  $p: parts~$n ${err}"
done
