"""Run Fig. 9 configs one after another on a Colab host, mirroring each run to Drive so a recycled runtime resumes.

usage: python colab_batch.py REPO DATA LOCAL DRIVE [--steps N] [--log-every N] RUN...
RUN = b<bits>_crs<examples>[_s<seed>][_writes], e.g. b4_crs1024, b4_crs50048_s1 (seed 1, default 0), b5_crs1024_writes (count_writes.py:
same training + ReRAM write counters, paper 7.8). LOCAL/<run> is the training dir; DRIVE/<run> holds RUN_FILES (config, env, log, latest checkpoint).
On start each run is restored from DRIVE when LOCAL lacks it; a run whose Drive log reached N steps is skipped. DRIVE/status.txt: one line per event.
The Drive log is never behind the Drive checkpoint (see mirror); resume trims log lines newer than the checkpoint.
Log and status go to Drive every log, the checkpoint every --ckpt-every steps: a recycled runtime loses < that many steps.
"""
import argparse, json, os, re, shutil, subprocess, sys, time


RUN_FILES = ("config.json", "env.jsonl", "checkpoint.pt", "log.jsonl", "writes.json")  # what a run needs to resume and be audited


def last_step(log):
    step = 0
    if os.path.exists(log):
        for line in open(log):
            try:
                step = max(step, json.loads(line)["step"])
            except (ValueError, KeyError):
                pass
    return step


def mirror(src, dst, checkpoint=True):
    # copy checkpoint before log (log copy >= checkpoint copy, the trainer appends the log first), then swap in log before
    # checkpoint: an interruption anywhere leaves the Drive log ahead of or equal to the Drive checkpoint, never behind
    names = [n for n in RUN_FILES if os.path.exists(os.path.join(src, n)) and (checkpoint or n != "checkpoint.pt")]
    for n in names:
        shutil.copyfile(os.path.join(src, n), os.path.join(dst, n + ".tmp"))
    for n in sorted(names, key=lambda n: n == "checkpoint.pt"):
        os.replace(os.path.join(dst, n + ".tmp"), os.path.join(dst, n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo"), ap.add_argument("data"), ap.add_argument("local"), ap.add_argument("drive")
    ap.add_argument("--steps", type=int, default=78200)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=5000,
                    help="mirror the checkpoint to Drive every N steps (and at run end); log and status every log. "
                         "Every log = ~680 MB per ~48 s on L4 -> hit the Drive upload rate limit after ~15 h")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    a.repo, a.local, a.drive = map(os.path.abspath, (a.repo, a.local, a.drive))  # training runs with cwd = repo/fig9_pilot
    if a.data != "synthetic":
        a.data = os.path.abspath(a.data)
    os.makedirs(a.local, exist_ok=True)
    status = os.path.join(a.drive, "status.txt")

    def note(msg):
        line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(status, "a") as f:
            f.write(line + "\n")

    os.makedirs(a.drive, exist_ok=True)
    for run in a.runs:
        m = re.fullmatch(r"b(\w+?)_crs(\d+)(?:_s(\d+))?(_writes)?", run)
        if not m:
            sys.exit(f"bad run name {run}")
        bits, crs, seed, writes = m.group(1), m.group(2), m.group(3) or "0", bool(m.group(4))
        local, drive = os.path.join(a.local, run), os.path.join(a.drive, run)
        os.makedirs(drive, exist_ok=True)
        if last_step(os.path.join(drive, "log.jsonl")) >= a.steps:
            note(f"{run} already done")
            continue
        if not os.path.exists(os.path.join(local, "checkpoint.pt")) and os.path.exists(os.path.join(drive, "checkpoint.pt")):
            os.makedirs(local, exist_ok=True)
            for name in RUN_FILES:
                if os.path.exists(os.path.join(drive, name)):
                    shutil.copyfile(os.path.join(drive, name), os.path.join(local, name))
            note(f"{run} restored from Drive at step {last_step(os.path.join(local, 'log.jsonl'))}")
        note(f"{run} start")
        out = open(os.path.join(a.local, run + ".out"), "a")
        p = subprocess.Popen([sys.executable, "count_writes.py" if writes else "train_author.py", a.data, "--bits", bits, "--crs", crs,
                              "--seed", seed, "--steps", str(a.steps), "--out", local, "--log-every", str(a.log_every)],
                             cwd=os.path.join(a.repo, "fig9_pilot"), stdout=out, stderr=subprocess.STDOUT)
        ckpt, seen = os.path.join(local, "checkpoint.pt"), None
        while True:
            done = p.poll() is not None
            m = os.path.getmtime(ckpt) if os.path.exists(ckpt) else None
            if m != seen:
                seen = m
                step = last_step(os.path.join(local, "log.jsonl"))
                mirror(local, drive, checkpoint=done or step % a.ckpt_every == 0 or step >= a.steps)
                note(f"{run} step {last_step(os.path.join(drive, 'log.jsonl'))}")
            if done:
                break
            time.sleep(15)
        if p.returncode != 0:
            note(f"{run} FAILED exit {p.returncode}, see {out.name}; batch stopped")
            sys.exit(1)
        note(f"{run} done")
    note("batch done")


if __name__ == "__main__":
    main()
