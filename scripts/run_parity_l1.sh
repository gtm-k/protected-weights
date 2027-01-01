#!/usr/bin/env bash
# L1 only. All paths and time bounds enter by argument or environment.
# The caller builds the reviewed upload archive before this script runs.
set -euo pipefail

python=${PYTHON:-}
repo_root=${QUANTLAB_REPO_ROOT:-}
artifacts_root=${QUANTLAB_ARTIFACTS_ROOT:-}
model=${MODEL_ROOT:-}
wikitext=${WIKITEXT_ROOT:-}
arc=${ARC_ROOT:-}
reference_root=${REFERENCE_ROOT:-}
oracle=${PARITY_ORACLE:-}
upload_archive=${UPLOAD_ARCHIVE:-}
bootstrap_work=${BOOTSTRAP_WORK:-}
uv=${UV_COMMAND:-}
archive_sha256=${ARCHIVE_SHA256:-}
source_sha=${SOURCE_SHA:-}
probe_seconds=${PROBE_SECONDS:-}
abort_after=${ABORT_AFTER_PROJECTED_SECONDS:-}
decode_timeout=${DECODE_TIMEOUT_SECONDS:-}
cgroup_root=${CGROUP_ROOT:-}
waiver_evidence=${WAIVER_EVIDENCE:-}
stamp=${PARITY_STAMP:-}

while (($#)); do
    case "$1" in
        --python) python=${2:?}; shift 2 ;;
        --repo-root) repo_root=${2:?}; shift 2 ;;
        --artifacts-root) artifacts_root=${2:?}; shift 2 ;;
        --model) model=${2:?}; shift 2 ;;
        --wikitext) wikitext=${2:?}; shift 2 ;;
        --arc) arc=${2:?}; shift 2 ;;
        --reference-root) reference_root=${2:?}; shift 2 ;;
        --oracle) oracle=${2:?}; shift 2 ;;
        --upload-archive) upload_archive=${2:?}; shift 2 ;;
        --bootstrap-work) bootstrap_work=${2:?}; shift 2 ;;
        --uv) uv=${2:?}; shift 2 ;;
        --archive-sha256) archive_sha256=${2:?}; shift 2 ;;
        --source-sha) source_sha=${2:?}; shift 2 ;;
        --probe-seconds) probe_seconds=${2:?}; shift 2 ;;
        --abort-after-projected-seconds) abort_after=${2:?}; shift 2 ;;
        --decode-timeout-seconds) decode_timeout=${2:?}; shift 2 ;;
        --cgroup-root) cgroup_root=${2:?}; shift 2 ;;
        --waiver-evidence) waiver_evidence=${2:?}; shift 2 ;;
        --stamp) stamp=${2:?}; shift 2 ;;
        *) printf 'Unknown L1 argument: %s\n' "$1" >&2; exit 2 ;;
    esac
done

for name in python repo_root artifacts_root model wikitext arc reference_root oracle \
            upload_archive bootstrap_work uv archive_sha256 source_sha probe_seconds abort_after decode_timeout; do
    if [[ -z "${!name}" ]]; then
        printf 'Required L1 input is missing: %s\n' "$name" >&2
        exit 2
    fi
done
# Resolve paths at the caller, so changing to the verified archive cannot change their meaning.
for name in repo_root artifacts_root model wikitext arc reference_root oracle upload_archive bootstrap_work; do
    case "${!name}" in
        /*|[A-Za-z]:/*) ;;
        *) printf 'L1 path must be absolute: %s\n' "$name" >&2; exit 2 ;;
    esac
done
for name in cgroup_root waiver_evidence; do
    if [[ -n "${!name}" ]]; then
        case "${!name}" in
            /*|[A-Za-z]:/*) ;;
            *) printf 'L1 path must be absolute: %s\n' "$name" >&2; exit 2 ;;
        esac
    fi
done
if [[ -z "$stamp" ]]; then stamp=$(date -u +%Y%m%dT%H%M%SZ); fi
if [[ ! "$stamp" =~ ^[0-9]{8}T[0-9]{6}Z$ ]]; then
    printf 'Invalid UTC stamp\n' >&2
    exit 2
fi
if [[ -e "$bootstrap_work" ]]; then
    printf 'Bootstrap work folder already exists\n' >&2
    exit 2
fi
run="$artifacts_root/runs/parity-l1-$stamp"
mkdir "$run"  # exclusive creation: an earlier run is never reused
exec > >(tee "$run/full.log") 2>&1
export PYTHONDONTWRITEBYTECODE=1

cgroup=()
if [[ -n "$cgroup_root" ]]; then cgroup=(--cgroup-root "$cgroup_root"); fi
bounds=(--abort-after-projected-seconds "$abort_after" --decode-timeout-seconds "$decode_timeout")
mode=(--profile qwen3-0.6b --mode final --allow-test qwen3-0.6b)
bootstrap_record="$bootstrap_work/bootstrap.json"
original=(encode validate --arm original "${mode[@]}" --inputs "model=$model"
          --out "$run/original" --run-id "$stamp-original" "${bounds[@]}" "${cgroup[@]}"
          --bootstrap-record "$bootstrap_record")

cd "$repo_root"
# Rehearse P1's full stage-0 command against the exact local upload archive.
# source_sha occupies the unused revision argument of the local bootstrap only;
# the local bootstrap record reports a null Hub commit, as P1 defines it.
"$python" - "$repo_root" "$upload_archive" "$bootstrap_work" "$uv" "$archive_sha256" "$source_sha" "${original[@]}" <<'PY'
import os
import subprocess
import sys
from pathlib import Path
from cloudrun import bootstrap

repo, archive, work, uv, archive_hash, source_sha = sys.argv[1:7]
environment = dict(os.environ)
environment.update(bootstrap.job_environment(Path(repo), revision=source_sha,
                   archive_sha256=archive_hash, source_sha=source_sha))
configuration = bootstrap.local_config(archive, workdir=work, uv=(uv,))
subprocess.run(bootstrap.command(configuration, "cloudrun", sys.argv[7:]),
               env=environment, check=True)
PY

# All remaining stages use the code and environment that P1 verified and installed.
python="$bootstrap_work/venv/bin/python"
cd "$bootstrap_work/code"
for arm in original magnitude hqq4 hqq8; do
    if [[ "$arm" != original ]]; then
        "$python" -B -m cloudrun encode validate --arm "$arm" "${mode[@]}" \
            --inputs "model=$model" --out "$run/$arm" --run-id "$stamp-$arm" \
            "${bounds[@]}" "${cgroup[@]}" --bootstrap-record "$bootstrap_record"
    fi
    # CUDA encode/validate and score must be separate processes (P6).
    "$python" -B -m cloudrun decode score --arm "$arm" "${mode[@]}" \
        --inputs "model=$model" "wikitext=$wikitext" "arc=$arc" "reference=$reference_root" "input-run=$run/$arm" \
        --out "$run/$arm/scored" --run-id "$stamp-$arm-score" --device cuda:0 --data-layout local \
        "${bounds[@]}" "${cgroup[@]}" --bootstrap-record "$bootstrap_record"
done
"$python" -B -m cloudrun encode validate --arm hqq4 "${mode[@]}" \
    --inputs "model=$model" --out "$run/hqq4-repeat" --run-id "$stamp-hqq4-repeat" \
    "${bounds[@]}" "${cgroup[@]}" --bootstrap-record "$bootstrap_record"

# P6 adds enough extra targets to reach at least 2N in each configuration.
shared_text=$("$python" - <<'PY'
from quantlab.hf32_contract import profile_named
profile = profile_named("qwen3-0.6b")
names = [name for name, spec in profile.tensor_specs().items() if spec.role is not None]
print("\n".join(names[:4]))
PY
)
mapfile -t shared <<< "$shared_text"
configurations=()
for executor in thread process; do
    for workers in 1 4 16; do
        configurations+=(--configuration "$executor:$workers:$probe_seconds")
    done
done
# A cloud job mounts its publish target; here it must exist first (publish refuses a missing folder).
mkdir "$run/probe-results"
if "$python" -B -m cloudrun probe --arm magnitude --profile qwen3-0.6b \
    --inputs "model=$model" --out "$run/probe" --publish-to "$run/probe-results" \
    --run-id "$stamp-probe" --shared "${shared[@]}" "${configurations[@]}" \
    "${cgroup[@]}" --bootstrap-record "$bootstrap_record"; then
    printf 'Local probe finished\n'
else
    probe_status=$?
    # No agreement is a recorded early result, never a rerun or a parity stop.
    "$python" - "$run/probe-results" "$probe_status" <<'PY'
import json
import sys
from pathlib import Path

receipt = Path(sys.argv[1]) / "failed-probe.json"
if not receipt.is_file():
    raise SystemExit(int(sys.argv[2]))
record = json.loads(receipt.read_bytes())
if record.get("comparison", {}).get("agreement") is not False:
    raise SystemExit(int(sys.argv[2]))
print("Local probe ended without agreement; failed-probe.json retained")
PY
fi

waiver=()
if [[ -n "$waiver_evidence" ]]; then waiver=(--waiver-evidence "$waiver_evidence"); fi
printf 'L1 run folder: %s\n' "$run"
"$python" -B -m cloudrun oracle-compare --run-folder "$run" --oracle "$oracle" \
    --artifacts-root "$artifacts_root" --model "$model" --hqq4-repeat "$run/hqq4-repeat" \
    --ppl-relative-tolerance 0.001 --arc-disagreements-max 4 --out "$run/parity.json" "${waiver[@]}"
