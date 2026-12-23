#!/bin/bash
set -euo pipefail

if (( $# != 1 )) || [[ -z "$1" ]]; then
    echo "usage: $0 <key name>" >&2
    exit 2
fi

key_name="$1"
service="ai-bridge"

api_key="$(pbpaste)"
if [[ -z "$api_key" || -z "${api_key//[[:space:]]/}" ]]; then
    echo "Clipboard is empty. Copy the API key first." >&2
    exit 1
fi
if [[ "$api_key" == *$'\n'* ]]; then
    echo "Clipboard contains more than one line. Copy only the API key." >&2
    exit 1
fi

if ! security add-generic-password -U -a "$key_name" -s "$service" -T "" -w "$api_key"; then
    echo "Failed to save the API key to the macOS Keychain." >&2
    exit 1
fi

echo "Saved API key for key '$key_name' (service $service). Each read now requires confirmation."
