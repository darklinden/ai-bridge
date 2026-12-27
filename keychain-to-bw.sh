#!/bin/bash
set -euo pipefail
set +x
umask 077

service="ai-bridge"
key_name=""
log_file=""
session=""
api_key=""
copied=""
existing_id=""
created_id=""
current_stage="startup"
source_state="untouched"
bw_state="unknown"
ca_cert=""
ca_source="node-default"

cleanup() {
    session=""
    api_key=""
    copied=""
    existing_id=""
    created_id=""
}
trap cleanup EXIT

usage() {
    cat <<'EOF'
Usage: ./keychain-to-bw.sh <name>

Move one API key from macOS Keychain (service ai-bridge, account <name>) into
Bitwarden as a login item named <name>, verify it, then remove the Keychain
item.

The Bitwarden vault is unlocked once through the official bw CLI. For a
private HTTPS server, set NODE_EXTRA_CA_CERTS or AI_BRIDGE_BW_CA_CERT to its
PEM CA certificate, or place it at ~/.config/Bitwarden/certificate.crt. If no
file is configured and Node rejects the server, the script can export the
public CA that macOS already trusts from your login or System Keychain to
that default path. A certificate already trusted by Node needs no extra file.

Failures are appended to tmp/keychain-to-bw.log next to this script; override
that path with KEYCHAIN_TO_BW_LOG. Logs contain names, stages, and exit codes,
never API keys or session tokens.
EOF
}

info() {
    local line
    line="$(date '+%Y-%m-%dT%H:%M:%S%z') $*"
    printf '%s\n' "$line"
    if [[ -n "$log_file" ]]; then
        printf '%s\n' "$line" >>"$log_file" 2>/dev/null || true
    fi
}

fail() {
    local code="$1" stage="$2" reason="$3" line
    line="$(date '+%Y-%m-%dT%H:%M:%S%z') FAIL stage=$stage key=$key_name bitwarden_item=$key_name exit=$code keychain=$source_state bitwarden=$bw_state reason=$reason"
    if [[ -n "$log_file" ]]; then
        printf '%s\n' "$line" >>"$log_file" 2>/dev/null || true
    fi
    printf '%s\n' "$line" >&2
    exit "$code"
}

if (($# != 1)) || [[ -z "$1" ]]; then
    usage >&2
    exit 2
fi
if [[ "$1" == *$'\n'* || "$1" == *$'\r'* || "$1" == -* ]]; then
    printf 'error: invalid key name\n' >&2
    exit 2
fi
key_name="$1"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
log_file="${KEYCHAIN_TO_BW_LOG:-$script_dir/tmp/keychain-to-bw.log}"
log_dir="$(dirname "$log_file")"
if ! mkdir -p "$log_dir" 2>/dev/null || ! : >>"$log_file" 2>/dev/null; then
    printf 'warning: cannot write log file %s; using terminal output only\n' "$log_file" >&2
    log_file=""
fi

info "START key=$key_name bitwarden_item=$key_name"
unset NODE_TLS_REJECT_UNAUTHORIZED
unset BW_SESSION BW_QUIET BW_NOINTERACTION

current_stage="startup"
for tool in security python3 bw; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        fail 1 "$current_stage" "missing_tool: $tool"
    fi
done
security_bin="$(command -v security)"
python_bin="$(command -v python3)"
bw_bin="$(command -v bw)"
openssl_bin=""
if command -v openssl >/dev/null 2>&1; then
    openssl_bin="$(command -v openssl)"
fi

current_stage="certificate"
home_dir="${HOME:-}"
default_ca=""
if [[ -n "$home_dir" ]]; then
    default_ca="$home_dir/.config/Bitwarden/certificate.crt"
fi
ca_cert="${AI_BRIDGE_BW_CA_CERT:-${NODE_EXTRA_CA_CERTS:-}}"
if [[ -n "$ca_cert" ]]; then
    ca_source="configured"
elif [[ -n "$default_ca" && ( -e "$default_ca" || -L "$default_ca" ) ]]; then
    ca_cert="$default_ca"
    ca_source="default-file"
fi
if [[ -n "$ca_cert" ]]; then
    if [[ ! -f "$ca_cert" || ! -r "$ca_cert" || ! -s "$ca_cert" ]]; then
        fail 1 "$current_stage" "ca_cert_unreadable: $ca_cert"
    fi
    ca_dir="$(cd "$(dirname "$ca_cert")" && pwd -P)" || fail 1 "$current_stage" "ca_cert_directory_unresolvable: $ca_cert"
    ca_dir="${ca_dir%/}"
    ca_cert="${ca_dir}/$(basename "$ca_cert")"
    export NODE_EXTRA_CA_CERTS="$ca_cert"
fi

tls_failure_pattern='UNABLE_TO_VERIFY_LEAF_SIGNATURE|SELF_SIGNED_CERT_IN_CHAIN|DEPTH_ZERO_SELF_SIGNED_CERT|UNABLE_TO_GET_ISSUER_CERT_LOCALLY|UNABLE_TO_GET_ISSUER_CERT|CERT_HAS_EXPIRED|CERT_NOT_YET_VALID|CERT_SIGNATURE_FAILURE|ERR_TLS_CERT_ALTNAME_INVALID|unable to verify the first certificate|unable to get local issuer certificate|Hostname/IP does not match certificate'
probe_exit=0
status_err="$("$bw_bin" status 2>&1 >/dev/null)" || probe_exit=$?
tls_probe_error=0
if [[ -n "$status_err" ]]; then
    if [[ "$status_err" =~ $tls_failure_pattern ]]; then
        tls_probe_error=1
    else
        status_err=""
        fail 1 "$current_stage" "bw_status_probe_failed_with_${ca_source}_ca exit=$probe_exit stderr_present=yes keychain_retained=yes"
    fi
fi
if ((tls_probe_error == 0 && probe_exit != 0)); then
    status_err=""
    fail 1 "$current_stage" "bw_status_probe_failed_with_${ca_source}_ca exit=$probe_exit keychain_retained=yes"
fi
if ((tls_probe_error == 1)); then
    status_err=""
    if [[ "$ca_source" != "node-default" ]]; then
        fail 1 "$current_stage" "bw_tls_verification_failed_with_${ca_source}_ca ca=$ca_cert keychain_retained=yes"
    fi
    if [[ -z "$openssl_bin" || -z "$default_ca" ]]; then
        fail 1 "$current_stage" "bw_tls_verification_failed_cannot_export_keychain_ca; set_NODE_EXTRA_CA_CERTS_to_trusted_pem keychain_retained=yes"
    fi
    status_json="$("$bw_bin" status 2>/dev/null || true)"
    server_info="$(printf '%s' "$status_json" | "$python_bin" -c '
import ipaddress
import json
import sys
import urllib.parse

try:
    data = json.load(sys.stdin)
    url = data.get("serverUrl")
    parsed = urllib.parse.urlsplit(url)
    host = parsed.hostname
    port = parsed.port or 443
    if parsed.scheme != "https" or not host or not 0 < port < 65536:
        sys.exit(2)
    try:
        ipaddress.ip_address(host)
        kind = "ip"
    except ValueError:
        kind = "dns"
except Exception:
    sys.exit(2)
sys.stdout.write("%s\t%s\t%s\n" % (host, port, kind))
' 2>/dev/null)" || server_info=""
    status_json=""
    IFS=$'\t' read -r tls_host tls_port tls_kind <<< "$server_info" || true
    if [[ -z "${tls_host:-}" || ! "${tls_port:-}" =~ ^[0-9]+$ ]]; then
        fail 1 "$current_stage" "bw_tls_verification_failed_server_url_unavailable keychain_retained=yes"
    fi
    connect_host="$tls_host"
    if [[ "$tls_host" == *:* ]]; then
        connect_host="[$tls_host]"
    fi
    server_chain_pem="$("$openssl_bin" s_client -connect "${connect_host}:${tls_port}" -servername "$tls_host" -showcerts </dev/null 2>/dev/null | awk '/^-----BEGIN CERTIFICATE-----$/{emit=1} emit{print} /^-----END CERTIFICATE-----$/{emit=0}')" || server_chain_pem=""
    chain_count="$(printf '%s\n' "$server_chain_pem" | grep -c '^-----BEGIN CERTIFICATE-----$' || true)"
    if [[ ! "$chain_count" =~ ^[1-9][0-9]*$ ]]; then
        fail 1 "$current_stage" "bw_tls_verification_failed_certificate_probe_error host=$tls_host:$tls_port keychain_retained=yes"
    fi
    staging_dir=""
    if ! mkdir -p "$script_dir/tmp" 2>/dev/null || ! staging_dir="$(mktemp -d "$script_dir/tmp/.bitwarden-ca.XXXXXX")"; then
        fail 1 "$current_stage" "bw_tls_verification_failed_cannot_create_ca_staging keychain_retained=yes"
    fi
    staging_ca="$staging_dir/candidate.pem"
    verify_args=()
    for ((chain_index=1; chain_index<=chain_count; chain_index++)); do
        chain_file="$staging_dir/chain-${chain_index}.pem"
        if ! printf '%s\n' "$server_chain_pem" | awk -v want="$chain_index" '/^-----BEGIN CERTIFICATE-----$/{count++} count==want{print} /^-----END CERTIFICATE-----$/{if(count==want) exit}' >"$chain_file" 2>/dev/null; then
            fail 1 "$current_stage" "bw_tls_verification_failed_cannot_stage_server_chain host=$tls_host:$tls_port keychain_retained=yes"
        fi
        verify_args+=( -c "$chain_file" )
    done
    if ! "$security_bin" verify-cert "${verify_args[@]}" -p ssl -s "$tls_host" >/dev/null 2>&1; then
        fail 1 "$current_stage" "bw_tls_verification_failed_and_macos_does_not_trust_server host=$tls_host:$tls_port keychain_retained=yes"
    fi
    candidate_pem=""
    seen_issuers=$'\n'
    for ((chain_index=chain_count; chain_index>=1; chain_index--)); do
        chain_cert_one="$(printf '%s\n' "$server_chain_pem" | awk -v want="$chain_index" '/^-----BEGIN CERTIFICATE-----$/{count++} count==want{print} /^-----END CERTIFICATE-----$/{if(count==want) exit}')"
        issuer_cn="$(printf '%s\n' "$chain_cert_one" | "$openssl_bin" x509 -noout -issuer -nameopt multiline 2>/dev/null | sed -n 's/^[[:space:]]*commonName[[:space:]]*=[[:space:]]*//p' | head -n 1)" || issuer_cn=""
        if [[ -z "$issuer_cn" || "$seen_issuers" == *$'\n'"$issuer_cn"$'\n'* ]]; then
            continue
        fi
        seen_issuers="${seen_issuers}${issuer_cn}"$'\n'
        for keychain_path in "$home_dir/Library/Keychains/login.keychain-db" "/Library/Keychains/System.keychain"; do
            if [[ -r "$keychain_path" ]]; then
                keychain_matches="$("$security_bin" find-certificate -a -c "$issuer_cn" -p "$keychain_path" 2>/dev/null || true)"
                if [[ -n "$keychain_matches" ]]; then
                    candidate_pem="${candidate_pem}${keychain_matches}"$'\n'
                fi
            fi
        done
    done
    chain_cert_one=""
    if [[ -z "$candidate_pem" ]]; then
        fail 1 "$current_stage" "bw_tls_verification_failed_trusted_ca_not_found host=$tls_host:$tls_port keychain_retained=yes"
    fi
    if [[ -e "$default_ca" || -L "$default_ca" ]]; then
        candidate_pem=""
        fail 1 "$current_stage" "bw_tls_verification_failed_default_ca_path_appeared path=$default_ca keychain_retained=yes"
    fi
    candidate_total="$(printf '%s\n' "$candidate_pem" | grep -c '^-----BEGIN CERTIFICATE-----$' || true)"
    verified_candidate=0
    trial_exit=0
    for ((candidate_index=1; candidate_index<=candidate_total; candidate_index++)); do
        candidate_one="$(printf '%s\n' "$candidate_pem" | awk -v want="$candidate_index" '/^-----BEGIN CERTIFICATE-----$/{count++} count==want{print} /^-----END CERTIFICATE-----$/{if(count==want) exit}')"
        printf '%s\n' "$candidate_one" >"$staging_ca"
        trial_exit=0
        trial_err="$(NODE_EXTRA_CA_CERTS="$staging_ca" "$bw_bin" status 2>&1 >/dev/null)" || trial_exit=$?
        if ((trial_exit == 0)) && [[ -z "$trial_err" ]]; then
            verified_candidate=1
            break
        fi
    done
    candidate_one=""
    trial_err=""
    candidate_pem=""
    if ((verified_candidate == 0)); then
        fail 1 "$current_stage" "bw_tls_verification_failed_no_keychain_candidate_verified_server_chain host=$tls_host:$tls_port keychain_retained=yes"
    fi
    if ! mkdir -p "$(dirname "$default_ca")" 2>/dev/null || ! mv -n "$staging_ca" "$default_ca" 2>/dev/null || [[ -e "$staging_ca" ]]; then
        fail 1 "$current_stage" "bw_tls_verification_failed_cannot_install_keychain_ca path=$default_ca keychain_retained=yes"
    fi
    ca_cert="$default_ca"
    ca_source="system-keychain"
    export NODE_EXTRA_CA_CERTS="$ca_cert"
    final_probe_exit=0
    status_err="$("$bw_bin" status 2>&1 >/dev/null)" || final_probe_exit=$?
    if ((final_probe_exit != 0)) || [[ -n "$status_err" ]]; then
        status_err=""
        rollback_exit=0
        mv -f "$ca_cert" "$staging_ca" 2>/dev/null || rollback_exit=$?
        if ((rollback_exit != 0)); then
            fail 1 "$current_stage" "bw_tls_verification_still_failed_after_keychain_ca_export exit=$final_probe_exit installed_ca_remains=yes keychain_retained=yes"
        fi
        fail 1 "$current_stage" "bw_tls_verification_still_failed_after_keychain_ca_export exit=$final_probe_exit installed_ca_removed=yes keychain_retained=yes"
    fi
fi
status_err=""
if [[ "$ca_source" == "node-default" ]]; then
    info "OK stage=certificate source=node-default tls_verification=enabled status_probe=passed"
else
    info "OK stage=certificate source=$ca_source path=$ca_cert tls_verification=enabled status_probe=passed"
fi

exact_item_id() {
    BW_SESSION="$session" "$bw_bin" list items --search "$key_name" 2>/dev/null |
        "$python_bin" -c '
import json
import sys

try:
    items = json.load(sys.stdin)
except Exception:
    sys.exit(3)
if not isinstance(items, list):
    sys.exit(3)
matches = [item for item in items if isinstance(item, dict) and item.get("name") == sys.argv[1]]
if len(matches) > 1:
    sys.exit(11)
if not matches:
    sys.exit(10)
identifier = matches[0].get("id")
if not isinstance(identifier, str) or not identifier:
    sys.exit(3)
sys.stdout.write(identifier)
' "$key_name"
}

current_stage="keychain_read"
read_status=0
api_key="$("$security_bin" find-generic-password -a "$key_name" -s "$service" -w 2>/dev/null)" || read_status=$?
if ((read_status != 0)); then
    api_key=""
    fail 1 "$current_stage" "keychain_read_failed_or_denied exit=$read_status"
fi
if [[ -z "$api_key" || "$api_key" == *$'\n'* || "$api_key" == *$'\r'* ]]; then
    api_key=""
    fail 1 "$current_stage" "keychain_value_empty_or_multiline"
fi
source_state="present"
info "OK stage=keychain_read account=$key_name service=$service"

current_stage="bitwarden_unlock"
unlock_status=0
session="$("$bw_bin" unlock --raw)" || unlock_status=$?
if ((unlock_status != 0)); then
    session=""
    fail 1 "$current_stage" "bw_unlock_failed exit=$unlock_status keychain_retained=yes"
fi
if [[ -z "$session" || ! "$session" =~ ^[A-Za-z0-9+/=_-]+$ ]]; then
    session=""
    fail 1 "$current_stage" "bw_returned_no_usable_session keychain_retained=yes"
fi
bw_state="not_checked"
info "OK stage=bitwarden_unlock method=bw_unlock_raw session_received=yes"

current_stage="bitwarden_lookup"
lookup_status=0
existing_id="$(exact_item_id)" || lookup_status=$?
if ((lookup_status == 10)); then
    existing_id=""
    bw_state="absent"
    info "OK stage=bitwarden_lookup item=$key_name existing=no"
elif ((lookup_status == 11)); then
    existing_id=""
    bw_state="ambiguous"
    fail 1 "$current_stage" "multiple_bitwarden_items_have_this_name keychain_retained=yes"
elif ((lookup_status != 0)); then
    existing_id=""
    fail 1 "$current_stage" "bitwarden_lookup_failed exit=$lookup_status keychain_retained=yes"
else
    bw_state="existing"
    fail 1 "$current_stage" "bitwarden_item_already_exists id=$existing_id; refusing_to_overwrite keychain_retained=yes"
fi
existing_id=""

current_stage="bitwarden_create"
create_status=0
printf '%s' "$api_key" |
    "$python_bin" -c '
import base64
import json
import sys

target, source, service = sys.argv[1:4]
secret = sys.stdin.read()
item = {
    "organizationId": None,
    "folderId": None,
    "type": 1,
    "reprompt": 0,
    "name": target,
    "notes": "Migrated from macOS Keychain service %s, account %s." % (service, source),
    "favorite": False,
    "login": {
        "uris": [],
        "username": source,
        "password": secret,
        "totp": None,
    },
    "fields": [],
}
payload = json.dumps(item, separators=(",", ":")).encode("utf-8")
sys.stdout.write(base64.b64encode(payload).decode("ascii"))
' "$key_name" "$key_name" "$service" |
    BW_SESSION="$session" "$bw_bin" create item >/dev/null 2>/dev/null || create_status=$?
if ((create_status != 0)); then
    bw_state="create_failed_or_unknown"
    fail 1 "$current_stage" "bitwarden_create_failed exit=$create_status keychain_retained=yes; check_vault_for_partial_item"
fi
bw_state="created_unverified"
info "OK stage=bitwarden_create item=$key_name state=created_unverified"

current_stage="bitwarden_verify"
created_lookup_status=0
created_id="$(exact_item_id)" || created_lookup_status=$?
if ((created_lookup_status != 0)); then
    created_id=""
    bw_state="created_unverified"
    fail 1 "$current_stage" "created_item_lookup_failed exit=$created_lookup_status keychain_retained=yes; bitwarden_item_was_created=yes"
fi
verify_status=0
copied="$(BW_SESSION="$session" "$bw_bin" get password "$created_id" 2>/dev/null)" || verify_status=$?
if ((verify_status != 0)); then
    copied=""
    fail 1 "$current_stage" "bitwarden_readback_failed exit=$verify_status keychain_retained=yes; bitwarden_item_was_created=yes"
fi
if [[ "$copied" != "$api_key" ]]; then
    copied=""
    bw_state="verification_mismatch"
    fail 1 "$current_stage" "bitwarden_value_mismatch keychain_retained=yes; inspect_and_remove_unverified_bitwarden_item"
fi
copied=""
bw_state="verified"
info "OK stage=bitwarden_verify item=$key_name id=$created_id value_matches=yes"

current_stage="keychain_delete"
delete_status=0
"$security_bin" delete-generic-password -a "$key_name" -s "$service" >/dev/null 2>&1 || delete_status=$?
if ((delete_status != 0)); then
    source_state="delete_failed"
    fail 1 "$current_stage" "keychain_delete_failed exit=$delete_status; bitwarden_copy_is_verified_and_both_copies_remain"
fi
source_state="removed"
info "OK stage=keychain_delete account=$key_name"
info "SUCCESS key=$key_name bitwarden_item=$key_name bitwarden_id=$created_id copied=verified keychain=removed log=$log_file"
