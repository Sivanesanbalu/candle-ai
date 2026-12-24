#!/usr/bin/env bash
# Paper-trade once per candle for RUN_SECONDS, saving each round to the results branch,
# then start the next workflow run so trading carries on without waiting for the schedule.
set -u
STEP=${STEP:-3600}
RUN_SECONDS=${RUN_SECONDS:-19800}   # 5.5 hours; GitHub ends a job at 6
end=$(( $(date +%s) + RUN_SECONDS ))

save() {
  git -C results add calls.jsonl SUMMARY.md || return 1
  git -C results diff --cached --quiet ||
    git -C results -c user.name="github-actions[bot]" \
      -c user.email="41898282+github-actions[bot]@users.noreply.github.com" \
      commit -qm "Record paper trades" || return 1
  git -C results push -q origin paper-results
}

finished() {
  python3 -c 'import sys, paper_once, server
sys.exit(sum("gross" in c for c in server.load()) < paper_once.TARGET)'
}

while :; do
  python3 paper_once.py || echo "round failed; trying again next candle"
  save || echo "save failed; trying again next candle"
  if finished; then echo "Target reached; stopping."; exit 0; fi
  next=$(( ($(date +%s) / STEP + 1) * STEP + STEP / 120 ))   # 30s after the hour
  [ "$next" -ge "$end" ] && break
  sleep $(( next - $(date +%s) ))
done
gh workflow run paper.yml --ref main
