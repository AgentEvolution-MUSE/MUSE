#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash launch.sh [options]

  -c, --config PATH         YAML path
                            (default: config/muse.yaml)
  -g, --cuda-devices IDS    Visible GPUs, e.g. 0,1,2,3
                            (default: inherited value or 0,1,2,3)
      --log PATH            Explicit log file; append when it already exists
      --log-dir DIR         Automatic log directory (default: DebugLogs)
      --foreground          Run in foreground, showing and saving output
      --no-conda            Use the current environment without activating Conda
      --dry-run             Show resolved settings without activating or launching
  -h, --help                Show this help

Relative config and log paths are resolved from this script's repository.
When --log and LOG_PATH are absent, the log path is generated as:
  <log-dir>/<config-name>_<YYYYmmdd_HHMMSS>_<launcher-pid>.log

CLI arguments override CONFIG_PATH, CUDA_VISIBLE_DEVICES, LOG_PATH and LOG_DIR.
Environment overrides: CONDA_ACTIVATE_PATH, CONDA_ENV_NAME, PYTHON_BIN,
VLLM_ENABLE_CUDA_COMPATIBILITY, VLLM_CUDA_COMPATIBILITY_PATH,
FLASHINFER_JIT_DIR, MUSE_CLEAR_FLASHINFER_CACHE, NCCL_DEBUG,
NCCL_P2P_DISABLE, TOKENIZERS_PARALLELISM and RAY_TMPDIR.
Default execution uses nohup in the background.
EOF
}

fail() {
    printf 'Error: %s\n' "$*" >&2
    exit 2
}

require_value() {
    [[ $# -ge 2 && -n "$2" && "$2" != --* ]] \
        || fail "$1 requires a value"
}

config_path=${CONFIG_PATH:-config/muse.yaml}
cuda_devices=${CUDA_VISIBLE_DEVICES-0,1,2,3}
log_path=${LOG_PATH:-}
log_dir=${LOG_DIR:-DebugLogs}
foreground=false
no_conda=false
dry_run=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        -c|--config)
            require_value "$@"
            config_path=$2
            shift 2
            ;;
        -g|--cuda-devices)
            require_value "$@"
            cuda_devices=$2
            shift 2
            ;;
        --log)
            require_value "$@"
            log_path=$2
            shift 2
            ;;
        --log-dir)
            require_value "$@"
            log_dir=$2
            shift 2
            ;;
        --foreground)
            foreground=true
            shift
            ;;
        --no-conda)
            no_conda=true
            shift
            ;;
        --dry-run)
            dry_run=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            fail "Unknown option: $1 (see --help)"
            ;;
    esac
done

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd -- "$repo_root"

[[ -n "$cuda_devices" ]] || fail 'CUDA devices must not be empty'
[[ -r "$config_path" && -f "$config_path" ]] \
    || fail "Config not readable: $config_path"
config_path=$(
    cd -- "$(dirname -- "$config_path")"
    printf '%s/%s' "$PWD" "$(basename -- "$config_path")"
)

config_name=$(basename -- "$config_path")
config_name=${config_name%.*}
if [[ -z "$log_path" ]]; then
    log_path="${log_dir}/${config_name}_$(date +%Y%m%d_%H%M%S)_$$.log"
fi
case "$log_path" in
    /*|[A-Za-z]:[\\/]*) ;;
    *) log_path="${repo_root}/${log_path}" ;;
esac

conda_activate=${CONDA_ACTIVATE_PATH:-}
if [[ -z "$conda_activate" ]] && ! "$no_conda"; then
    if command -v conda >/dev/null 2>&1; then
        conda_activate="$(conda info --base)/bin/activate"
    elif ! "$dry_run"; then
        fail 'Conda is not on PATH; set CONDA_ACTIVATE_PATH or use --no-conda'
    fi
fi
conda_env=${CONDA_ENV_NAME:-qwen35}
python_bin=${PYTHON_BIN:-python}
compat_enabled=${VLLM_ENABLE_CUDA_COMPATIBILITY:-0}
compat_path=${VLLM_CUDA_COMPATIBILITY_PATH:-}
user_tag=${USER:-muse}
flashinfer_jit_dir=${FLASHINFER_JIT_DIR:-/tmp/flashinfer_cache_${user_tag}}
clear_flashinfer_cache=${MUSE_CLEAR_FLASHINFER_CACHE:-0}
nccl_debug=${NCCL_DEBUG:-WARN}
nccl_p2p_disable=${NCCL_P2P_DISABLE:-0}
tokenizers_parallelism=${TOKENIZERS_PARALLELISM:-false}
ray_tmpdir=${RAY_TMPDIR:-/tmp/ray_main_${user_tag}}

printf 'Config: %s\nCUDA_VISIBLE_DEVICES: %s\nLog: %s\n' \
    "$config_path" "$cuda_devices" "$log_path"
if "$no_conda"; then
    printf 'Conda: use current environment\n'
else
    printf 'Conda: %s %s\n' "$conda_activate" "$conda_env"
fi
if [[ "$compat_enabled" == 1 ]]; then
    printf 'vLLM CUDA compatibility: enabled (%s)\n' "$compat_path"
else
    printf 'vLLM CUDA compatibility: disabled\n'
fi
printf 'Runtime env: FLASHINFER_JIT_DIR=%s RAY_TMPDIR=%s NCCL_DEBUG=%s NCCL_P2P_DISABLE=%s TOKENIZERS_PARALLELISM=%s\n' \
    "$flashinfer_jit_dir" "$ray_tmpdir" "$nccl_debug" "$nccl_p2p_disable" "$tokenizers_parallelism"
printf 'Command: '
printf '%q ' "$python_bin" -u "$repo_root/launch.py" --config "$config_path"
printf '\n'

if "$dry_run"; then
    printf 'Dry run: nothing launched, no log created.\n'
    exit 0
fi

if ! "$no_conda"; then
    [[ -r "$conda_activate" ]] \
        || fail "Conda activation script not readable: $conda_activate"
    # Conda activation scripts may reference unset variables.
    set +u
    source "$conda_activate" "$conda_env"
    set -u
fi

command -v "$python_bin" >/dev/null 2>&1 \
    || fail "Python executable not found: $python_bin"
export CUDA_VISIBLE_DEVICES="$cuda_devices"

if [[ -n "${CONDA_PREFIX:-}" ]]; then
    stubs_path="${CONDA_PREFIX}/targets/x86_64-linux/lib/stubs"
    if [[ -d "$stubs_path" ]]; then
        export LIBRARY_PATH="${stubs_path}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
        export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${stubs_path}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    else
        export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi
fi
if [[ "$compat_enabled" == 1 ]]; then
    [[ -n "$compat_path" && -d "$compat_path" ]] \
        || fail 'VLLM_CUDA_COMPATIBILITY_PATH must be a readable directory when compatibility is enabled'
    export VLLM_ENABLE_CUDA_COMPATIBILITY=1
    export VLLM_CUDA_COMPATIBILITY_PATH="$compat_path"
    export LD_LIBRARY_PATH="${compat_path}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
else
    export VLLM_ENABLE_CUDA_COMPATIBILITY=0
fi

export FLASHINFER_JIT_DIR="$flashinfer_jit_dir"
mkdir -p -- "$FLASHINFER_JIT_DIR"
if [[ "$clear_flashinfer_cache" == 1 && "$FLASHINFER_JIT_DIR" != "/" && "$FLASHINFER_JIT_DIR" != "/tmp" ]]; then
    rm -rf -- "${FLASHINFER_JIT_DIR:?}"/*
fi

export NCCL_DEBUG="$nccl_debug"
export NCCL_P2P_DISABLE="$nccl_p2p_disable"
export TOKENIZERS_PARALLELISM="$tokenizers_parallelism"
export RAY_TMPDIR="$ray_tmpdir"
mkdir -p -- "$RAY_TMPDIR"

mkdir -p -- "$(dirname -- "$log_path")"
printf '\n[Launcher] %s\n[Launcher] config=%s cuda=%s\n' \
    "$(date -Iseconds)" "$config_path" "$cuda_devices" >> "$log_path"

if "$foreground"; then
    "$python_bin" -u "$repo_root/launch.py" \
        --config "$config_path" 2>&1 | tee -a "$log_path"
else
    nohup "$python_bin" -u "$repo_root/launch.py" \
        --config "$config_path" >> "$log_path" 2>&1 < /dev/null &
    launch_pid=$!
    printf 'Submitted in background. PID: %s\n' "$launch_pid"
    printf 'Follow log: tail -f %q\n' "$log_path"
fi
