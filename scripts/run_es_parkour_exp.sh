#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: run_es_parkour_exp.sh <P1|P2|P1_feat|P0|P1_parkour|P2_parkour|T_soft|T_strict|P3_native|smoke-*>
       [--teacher FILE] [--init-from FILE] [--out DIR] [--sync-dir DIR] [--seed N]
       [--total-iterations N] [--resume-auto] [--eval-after] [--eval-500]
       [--sync-interval SEC] [--dry-run] [-- EXTRA_ARGS...]
USAGE
}

die() { printf '%s\n' "$*" >&2; exit 1; }

case ${1:-} in
    -h|--help) usage; exit 0 ;;
    P1|P2|P1_feat|P0|P1_parkour|P2_parkour|T_soft|T_strict|P3_native|smoke-P1|smoke-P2|smoke-P1_feat|smoke-P0|smoke-P1_parkour|smoke-P2_parkour|smoke-T_soft|smoke-T_strict|smoke-P3_native) raw_preset=$1; shift ;;
    *) usage >&2; exit 2 ;;
esac

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
preset=${raw_preset#smoke-}
need_teacher=1
is_native_distill=0
case $preset in
    P1)         name=P1_es_parkour_resnet18_sew_tdbn ;;
    P2)         name=P2_es_parkour_resnet18_sewor_ac ;;
    P1_feat)    name=P1_feat_es_parkour_resnet18_sew_tdbn ;;
    P0)         name=P0_es_parkour_resnet18_vanilla_bn ;;
    P1_parkour) name=P1_parkour_es_parkour_resnet18_sew_tdbn ;;
    P2_parkour) name=P2_parkour_es_parkour_resnet18_sewor_ac ;;
    T_soft)     name=T_soft_es_parkour_scandots_ppo; need_teacher=0 ;;
    T_strict)   name=T_strict_es_parkour_scandots_ppo; need_teacher=0 ;;
    P3_native)  name=P3_native_es_parkour_scandots_sewor; is_native_distill=1 ;;
esac

total=
smoke_args=()
category=03_baselines
topic=presets
if [[ $raw_preset == smoke-* ]]; then
    name=smoke-$name
    total=5
    category=06_infra_smoke
    if ((need_teacher)); then
        smoke_args+=(--num-envs 16 --steps 20 --bptt-steps 10 --warmup-iterations 2 --dagger-iterations 1 --checkpoint-interval 0 --diagnostics-interval 1 --energy)
    else
        smoke_args+=(--num-envs 32 --steps 20 --ppo-epochs 2 --ppo-minibatches 2 --checkpoint-interval 0 --diagnostics-interval 1)
    fi
fi

out=
teacher=
init_from=
sync_dir=
sync_interval=180
seed=
resume=0
eval_after=0
eval_500=0
dry_run=0

while (($#)); do
    case $1 in
        --teacher|--init-from|--category|--topic|--out|--sync-dir|--seed|--total-iterations|--sync-interval)
            [[ -n ${2:-} && $2 != --* ]] || die "Missing value for $1"
            case $1 in
                --teacher) teacher=$2 ;;
                --init-from) init_from=$2 ;;
                --category) category=$2 ;;
                --topic) topic=$2 ;;
                --out) out=$2 ;;
                --sync-dir) sync_dir=$2 ;;
                --seed) seed=$2 ;;
                --total-iterations) total=$2 ;;
                --sync-interval) sync_interval=$2 ;;
            esac
            shift 2 ;;
        --resume-auto) resume=1; shift ;;
        --eval-after) eval_after=1; shift ;;
        --eval-500) eval_500=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        --) shift; break ;;
        *) die "Unknown launcher option: $1 (pass benchmark arguments after --)" ;;
    esac
done

if [[ -z $out ]]; then
    out="$repo/runs/es_parkour/a1/$category/$topic/$name"
fi

[[ -z $total || $total =~ ^(0|[1-9][0-9]*)$ ]] || die "--total-iterations must be a nonnegative integer"
[[ -z $seed || $seed =~ ^[0-9]+$ ]] || die "--seed must be a nonnegative integer"
[[ $sync_interval =~ ^[1-9][0-9]*$ ]] || die "--sync-interval must be a positive integer"

if ((need_teacher && !is_native_distill)) && [[ -z $teacher ]]; then
    for candidate in \
        "$repo/artifacts/teachers/wmp-a1-15000.pt" \
        "/content/drive/MyDrive/es_wmp_cache/wmp-a1-15000.pt" \
        "/content/drive/MyDrive/es_wmp_cache/teachers/wmp-a1-15000.pt" \
        "/content/drive/MyDrive/shim_cache/wmp-a1-15000.pt" \
        "/content/drive/MyDrive/shim_cache/teachers/wmp-a1-15000.pt" \
        "/content/wmp-a1-15000.pt"; do
        if [[ -f $candidate ]]; then
            teacher=$candidate
            break
        fi
    done
fi
if ((need_teacher && is_native_distill)) && [[ -z $teacher ]]; then
    for candidate in \
        "$repo/runs/es-parkour-short/T_strict_es_parkour_scandots_ppo/teacher.pt" \
        "$repo/runs/es-parkour-short/P3_native_two_stage/T_strict/teacher.pt" \
        "$repo/runs/es-parkour-short/T_soft_es_parkour_scandots_ppo/teacher.pt"; do
        if [[ -f $candidate ]]; then
            teacher=$candidate
            break
        fi
    done
fi
if ((need_teacher)); then
    [[ -n $teacher ]] || die "Cannot find teacher checkpoint for $preset; pass --teacher FILE"
    if ((!dry_run)); then
        [[ -f $teacher ]] || die "Teacher checkpoint does not exist: $teacher"
    fi
fi
if [[ -n $init_from ]] && ((!dry_run)); then
    [[ -f $init_from ]] || die "Init checkpoint does not exist: $init_from"
fi

out=$(realpath -m -- "$out")
if [[ -n $sync_dir ]]; then
    sync_dir=$(realpath -m -- "$sync_dir")
    [[ $sync_dir != "$out" ]] || sync_dir=
fi

python_override=${ES_WMP_PYTHON:-${SHIM_PYTHON:-}}
if [[ -n $python_override ]]; then
    python=$(command -v -- "$python_override") || die "Cannot find Python interpreter: $python_override"
else
    env_name=${ES_WMP_ENV_NAME:-${SHIM_ENV_NAME:-es_wmp}}
    python=
    candidates=()
    if [[ -n ${MAMBA_ROOT_PREFIX:-} ]]; then
        candidates+=("$MAMBA_ROOT_PREFIX/envs/$env_name/bin/python")
    fi
    candidates+=(
        "/content/es-wmp-mamba/envs/$env_name/bin/python"
        "$HOME/.local/share/es-wmp-mamba/envs/$env_name/bin/python"
        "/content/shim-mamba/envs/${SHIM_ENV_NAME:-shim}/bin/python"
        "$HOME/.local/share/shim-mamba/envs/${SHIM_ENV_NAME:-shim}/bin/python"
        "$HOME/miniconda3/envs/wmp_lab/bin/python"
    )
    for candidate in "${candidates[@]}"; do
        if [[ -x $candidate ]]; then
            python=$candidate
            break
        fi
    done
    if [[ -z $python ]]; then
        python=$(command -v python3) || die "Cannot find python3"
    fi
fi
[[ $python == /* ]] || python="$PWD/$python"
cd -- "$repo"
export ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 MPLBACKEND=Agg

shopt -s nullglob
copy_files() {
    local destination=$1 file temp
    shift
    if (($# == 0)); then
        return 0
    fi
    mkdir -p -- "$destination" || return
    if command -v rsync >/dev/null 2>&1; then
        rsync -a -- "$@" "$destination/"
        return
    fi
    for file; do
        if [[ -f $destination/${file##*/} ]] &&
            [[ $(stat -c '%s:%y' -- "$file") == "$(stat -c '%s:%y' -- "$destination/${file##*/}")" ]]; then
            continue
        fi
        temp=$(mktemp -- "$destination/.espk-sync.XXXXXX") || return
        if ! cp -a -- "$file" "$temp" || ! mv -f -- "$temp" "$destination/${file##*/}"; then
            rm -f -- "$temp"
            return 1
        fi
    done
}

copy_artifacts() {
    local source=$1 destination=$2 file
    local files=()
    for file in "$source"/console.log "$source"/validation.json "$source"/student*.pt "$source"/teacher*.pt "$source"/event_frame.npy; do
        [[ ! -f $file ]] || files+=("$file")
    done
    copy_files "$destination" "${files[@]}"
}

if ((resume)) && ((!dry_run)) && [[ -n $sync_dir ]]; then
    mkdir -p -- "$out"
    if [[ -z $(find "$out" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
        copy_artifacts "$sync_dir" "$out"
    fi
fi

cmd=("$python" scripts/bench_parkour.py
     --preset "$preset"
     --out "$out"
     --headless)
if ((need_teacher)); then
    cmd+=(--teacher "$teacher" --energy)
fi
if [[ -n $init_from ]]; then
    cmd+=(--init-from "$init_from")
fi
if [[ -n $total ]]; then
    cmd+=(--total-iterations "$total" --iterations "$total")
fi
if ((resume)); then
    cmd+=(--resume-auto)
fi
if [[ -n $seed ]]; then
    cmd+=(--seed "$seed")
fi
if [[ ${DISABLE_KIT_DRIVER_BYPASS:-0} != 1 ]]; then
    cmd+=(--kit_args=--/rtx/verifyDriverVersion/enabled=false)
fi
cmd+=("${smoke_args[@]}" "$@")

printf 'Command:'
printf ' %q' "${cmd[@]}"
printf '\n'
if ((dry_run)); then
    exit 0
fi

mkdir -p -- "$out"
sync_pid=
cleanup() {
    if [[ -n $sync_pid ]]; then
        kill "$sync_pid" 2>/dev/null || true
        wait "$sync_pid" 2>/dev/null || true
    fi
    if [[ -n $sync_dir ]]; then
        copy_artifacts "$out" "$sync_dir" || true
    fi
}
trap cleanup EXIT

if [[ -n $sync_dir ]]; then
    (
        trap 'exit 0' TERM INT
        while true; do
            sleep "$sync_interval" &
            wait $! || true
            copy_artifacts "$out" "$sync_dir" || true
        done
    ) &
    sync_pid=$!
fi

validation_passed() {
    local json_path=$1
    [[ -f $json_path ]] && "$python" -c 'import json, sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d.get("status") == "passed" else 1)' "$json_path" 2>/dev/null
}

run_tolerate_teardown() {
    local expected_json=$1
    shift
    local rc=0
    "$@" || rc=$?
    if ((rc != 0)); then
        if validation_passed "$expected_json"; then
            printf 'Notice: command exited %d during Isaac Sim teardown, but %s status=passed; continuing.\n' "$rc" "$expected_json" >&2
            return 0
        fi
        return "$rc"
    fi
}

run_tolerate_teardown "$out/validation.json" "${cmd[@]}"

if ((eval_after)) && [[ -f $out/student.pt ]]; then
    kit_arg=()
    if [[ ${DISABLE_KIT_DRIVER_BYPASS:-0} != 1 ]]; then
        kit_arg=(--kit_args=--/rtx/verifyDriverVersion/enabled=false)
    fi
    run_tolerate_teardown "$out/eval_mixed/validation.json" \
        "$python" scripts/eval_visual.py es-parkour \
            --headless --purpose formal --terrain mixed --num-envs 32 --steps 250 \
            --flow-mode analytical --energy --seed "${seed:-1}" \
            --checkpoint "$out/student.pt" --out "$out/eval_mixed" "${kit_arg[@]}"
    run_tolerate_teardown "$out/eval_stop_and_go/validation.json" \
        "$python" scripts/eval_visual.py es-parkour \
            --headless --purpose formal --terrain parkour --num-envs 32 --steps 250 \
            --flow-mode analytical --pause-at 15 --pause-trigger-distance 1.6 \
            --pause-steps 25 --stop-speed 0.15 --energy --seed "${seed:-1}" \
            --checkpoint "$out/student.pt" --out "$out/eval_stop_and_go" "${kit_arg[@]}"
    if [[ -n $sync_dir ]]; then
        mkdir -p -- "$sync_dir/eval_mixed" "$sync_dir/eval_stop_and_go"
        copy_files "$sync_dir/eval_mixed" "$out/eval_mixed/validation.json"
        copy_files "$sync_dir/eval_stop_and_go" "$out/eval_stop_and_go/validation.json"
    fi
    if ((eval_500)); then
        run_tolerate_teardown "$out/eval_mixed_500/validation.json" \
            "$python" scripts/eval_visual.py es-parkour \
                --headless --purpose formal --terrain mixed --num-envs 32 --steps 500 \
                --flow-mode analytical --energy --seed "${seed:-1}" \
                --checkpoint "$out/student.pt" --out "$out/eval_mixed_500" "${kit_arg[@]}"
        run_tolerate_teardown "$out/eval_stop_and_go_500/validation.json" \
            "$python" scripts/eval_visual.py es-parkour \
                --headless --purpose formal --terrain parkour --num-envs 32 --steps 500 \
                --flow-mode analytical --pause-at 15 --pause-trigger-distance 1.6 \
                --pause-steps 25 --stop-speed 0.15 --energy --seed "${seed:-1}" \
                --checkpoint "$out/student.pt" --out "$out/eval_stop_and_go_500" "${kit_arg[@]}"
        if [[ -n $sync_dir ]]; then
            mkdir -p -- "$sync_dir/eval_mixed_500" "$sync_dir/eval_stop_and_go_500"
            copy_files "$sync_dir/eval_mixed_500" "$out/eval_mixed_500/validation.json"
            copy_files "$sync_dir/eval_stop_and_go_500" "$out/eval_stop_and_go_500/validation.json"
        fi
    fi
fi
