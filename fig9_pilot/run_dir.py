"""Run directory shared by the training scripts: lock, config identity, log trimming, atomic checkpoint.

RUN_DIR/config.json     settings; a resume with different settings is refused
RUN_DIR/log.jsonl       one line per log window
RUN_DIR/checkpoint.pt   latest state, written at every log line
RUN_DIR/env.jsonl       one line per process start: host versions + numeric settings in force (a resume may land on another host)
"""
import fcntl, json, os, platform, subprocess, sys, time
import numpy
import torch

MEASUREMENT_ONLY = {"sample_every"}  # affects what is logged, not the training, so it may differ on resume


def write_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)  # an interrupted save leaves the previous checkpoint intact


def cpu(t):
    return t.detach().to("cpu").clone()


def _cmd(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=30).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def record_env(out, start, device):
    """Append this process's environment to RUN_DIR/env.jsonl. Call after the device is picked: flags are read as set, not as defaults."""
    env = dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), start_step=start,
               commit=_cmd("git", "-C", os.path.dirname(os.path.abspath(__file__)), "describe", "--always", "--dirty"),
               python=platform.python_version(), os=platform.platform(), cpu=platform.processor() or platform.machine(),
               torch=torch.__version__, numpy=numpy.__version__, device=device.type)
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        env.update(gpu=p.name, capability=list(torch.cuda.get_device_capability(device)), gpu_mem_gib=round(p.total_memory / 2**30, 1),
                   driver=_cmd("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
                   cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                   tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32,
                   cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark)
    with open(os.path.join(out, "env.jsonl"), "a") as f:
        f.write(json.dumps(env) + "\n")


def open_run(out, config):
    """Lock RUN_DIR and resume it. Returns (lock to keep open, log_path, ckpt_path, checkpoint or None, its step)."""
    os.makedirs(out, exist_ok=True)
    lock = open(os.path.join(out, "lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"{out} is in use by another process")
    cfg_path, log_path, ckpt_path = (os.path.join(out, n) for n in ("config.json", "log.jsonl", "checkpoint.pt"))
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            old = json.load(f)
        same = lambda c: {k: v for k, v in c.items() if k not in MEASUREMENT_ONLY}
        if same(old) != same(config):
            diff = {k: (old.get(k), v) for k, v in same(config).items() if same(old).get(k) != v}
            sys.exit(f"settings differ from {cfg_path} (saved, requested): {diff}")
    else:
        with open(cfg_path, "w") as f:
            json.dump(config, f, indent=1)

    ck = torch.load(ckpt_path, map_location="cpu") if os.path.exists(ckpt_path) else None
    start = ck["step"] if ck else 0
    # drop log lines newer than the checkpoint (or partially written)
    kept = []
    if os.path.exists(log_path):
        with open(log_path) as f:
            for line in f:
                try:
                    if json.loads(line)["step"] <= start:
                        kept.append(line)
                except (ValueError, KeyError):
                    pass
    with open(log_path + ".tmp", "w") as f:
        f.writelines(kept)
    os.replace(log_path + ".tmp", log_path)
    return lock, log_path, ckpt_path, ck, start
