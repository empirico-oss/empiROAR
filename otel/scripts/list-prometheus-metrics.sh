#!/usr/bin/env sh
# List metric names Prometheus has from the otel-collector (and optionally filter).
# Run with: ./list-prometheus-metrics.sh [grep_pattern]
# Example: ./list-prometheus-metrics.sh system
# Requires: Prometheus on localhost:9090 (or set PROMETHEUS_URL)

set -e
PROMETHEUS_URL="${PROMETHEUS_URL:-http://localhost:9090}"
GREP="${1:-}"

echo "Querying Prometheus at $PROMETHEUS_URL for metric names..."
echo ""

# Get all metric names from the API
RAW=$(curl -sG "${PROMETHEUS_URL}/api/v1/label/__name__/values")
if command -v jq >/dev/null 2>&1; then
  NAMES=$(echo "$RAW" | jq -r '.data[]' 2>/dev/null | sort -u)
else
  NAMES=$(echo "$RAW" | sed 's/","/\n/g' | sed 's/.*"data":\["//;s/"\].*//;s/"//g' | tr ',' '\n' | sort -u)
fi

if [ -n "$GREP" ]; then
  echo "Metric names containing \"$GREP\":"
  echo "$NAMES" | grep -i "$GREP" || echo "(none)"
else
  echo "All metric names (first 80):"
  echo "$NAMES" | head -80
  echo ""
  echo "Total count: $(echo "$NAMES" | wc -l)"
  echo ""
  echo "Tip: run with an argument to filter, e.g. ./list-prometheus-metrics.sh system"
fi

echo ""
echo "To inspect a specific metric in Prometheus UI:"
echo "  Open ${PROMETHEUS_URL}/graph and query e.g. {__name__=~\".*system.*\"}"
echo "To check scrape health: ${PROMETHEUS_URL}/targets"
