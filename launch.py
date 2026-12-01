"""Launch a MUSE experiment from a YAML configuration profile."""
import argparse
import logging
import os
from pathlib import Path
import random
import sys
import yaml

from muse.paths import REPO_ROOT, resolve_config_paths, environment_launch_script


def set_seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


from muse.config_loader import load_config


def setup_logging():
    logging.basicConfig(level=logging.INFO,
                        format='[%(asctime)s] %(levelname)s %(name)s: %(message)s',
                        datefmt='%Y-%m-%d %H:%M:%S', stream=sys.stdout, force=True)
    logging.getLogger('vllm').setLevel(logging.WARNING)


def main():
    parser = argparse.ArgumentParser(description='MUSE Launcher')
    parser.add_argument('--config', default='config/muse.yaml',
                        help='YAML path (relative paths resolve from the repository)')
    parser.add_argument('--cuda-devices', default=None,
                        help='Optional CUDA_VISIBLE_DEVICES value applied before torch/runtime initialization')
    parser.add_argument('--check-config', action='store_true',
                        help='Validate YAML, runtime aliases and local paths without starting models or services')
    args = parser.parse_args()
    if args.cuda_devices is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.cuda_devices)
    config = load_config(args.config)
    from muse.configuration import normalize_model_runtime_config
    config = normalize_model_runtime_config(config)
    from muse.validation import validate_config
    validate_config(config)
    if args.check_config:
        builtin_engine = config.get("engine", {}).get("engine_type", "evolution") in {"base", "evolution"}
        if builtin_engine or config.get("env", {}).get("launch_script"):
            script = environment_launch_script(config)
            if not Path(script).is_file():
                parser.error(f'Environment launch script does not exist: {script}')
        if not builtin_engine:
            print('Custom engine: shared loading and registration checked; engine-specific semantics are owned by its implementation.')
        print(f'Configuration valid: {args.config}')
        print('Model availability, environment installation and GPU execution are not checked.')
        return
    os.chdir(REPO_ROOT)
    setup_logging()
    set_seed(int(config.get("seed", 24)))
    from muse import load_engine
    engine = load_engine(config, type=config.get('engine', {}).get('engine_type', 'evolution'))
    try:
        engine.run()
    finally:
        close = getattr(engine, 'close', None)
        if callable(close):
            close()


if __name__ == '__main__':
    main()
