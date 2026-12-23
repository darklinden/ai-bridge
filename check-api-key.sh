#!/bin/bash
set -euo pipefail

if (( $# != 1 )) || [[ -z "$1" ]]; then
    echo "usage: $0 <key name>" >&2
    exit 2
fi

key_name="$1"
service="ai-bridge"

if ! api_key="$(security find-generic-password -a "$key_name" -s "$service" -w 2>/dev/null)"; then
    echo "No API key found for key '$key_name' (service $service), or access was not allowed." >&2
    exit 1
fi
if [[ -z "$api_key" || "$api_key" == *$'\n'* ]]; then
    echo "The stored API key for key '$key_name' (service $service) is empty or malformed." >&2
    exit 1
fi

printf "API key found for key '%s' (service %s): %d characters\n" "$key_name" "$service" "${#api_key}"
