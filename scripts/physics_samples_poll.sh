#!/usr/bin/env bash
# Poll for Rocky's new ITk physics-sample ntuples (VBFH125_ZZ4nu, Zmumu).
#
# Cheap search by name, limited depth, files newer than 2026-12-01. Exits 0
# with the hits on stdout as soon as anything matches, or exits 2 at
# DEADLINE (default Thu 3 Dec 09:00 ET) so the caller can report.
#
#   INTERVAL=1800 bash scripts/physics_samples_poll.sh >> poll.log
set -u
INTERVAL=${INTERVAL:-1800}
DEADLINE=${DEADLINE:-"2026-12-03 09:00"}
SINCE=${SINCE:-"2026-12-01"}
REPO=/data/home/matmauro/codice/PV-Finder
PATTERNS=(-iname '*VBFH*' -o -iname '*ZZ4nu*' -o -iname '*Zmumu*' -o -iname '*Zmm*'
          -o -iname 'user.rgarg*' -o -iname '*mc21*' -o -iname '*PVFinderData*')

search() {
    {
        find /share/lazy -maxdepth 4 -newermt "$SINCE" \( "${PATTERNS[@]}" \) 2>/dev/null
        find "$REPO/data" /share/lazy/rocky /share/lazy/pv-finder -maxdepth 6 \
            -newermt "$SINCE" \( "${PATTERNS[@]}" \) 2>/dev/null
        find /data/home/matmauro -maxdepth 3 -newermt "$SINCE" -iname '*.root' \
            \( -iname '*VBF*' -o -iname '*Zmumu*' -o -iname '*ZZ4nu*' -o -iname 'user.rgarg*' \) 2>/dev/null
    } | grep -v "/outputs/\|/presentations/\|/\.git/" | sort -u
}

end=$(date -d "$DEADLINE" +%s)
while true; do
    hits=$(search)
    echo "[$(date '+%F %T %Z')] poll: $(echo -n "$hits" | grep -c .) hit(s)"
    if [[ -n "$hits" ]]; then
        echo "$hits"
        exit 0
    fi
    if (( $(date +%s) >= end )); then
        echo "deadline $DEADLINE reached, nothing found"
        exit 2
    fi
    sleep "$INTERVAL"
done
