"""Check that interrupting and resuming train.py gives the same result as running straight through.

Uses synthetic data and needs a GPU (cuda or mps). usage: python test_resume.py WORK_DIR
WORK_DIR must not exist yet.
"""
import json, os, signal, subprocess, sys
import torch

here = os.path.dirname(os.path.abspath(__file__))
work = os.path.abspath(sys.argv[1])
os.makedirs(work)


def cmd(name, bits, *extra):
    return [sys.executable, os.path.join(here, "train.py"), "synthetic", "--out",
            os.path.join(work, name), "--bits", bits, "--crs", "192", "--steps", "60",
            "--log-every", "10", "--sample-every", "7", *extra]


def train(name, bits, *extra):
    subprocess.run(cmd(name, bits, *extra), check=True, stdout=subprocess.DEVNULL)


def result(name):
    ck = torch.load(os.path.join(work, name, "checkpoint.pt"))
    with open(os.path.join(work, name, "log.jsonl")) as f:
        rows = [{k: v for k, v in json.loads(line).items() if k != "seconds"} for line in f]
    return ck, rows


def flat(ck):
    out = {f"model.{k}": v for k, v in ck["model"].items()}
    out.update({f"vel.{i}": v for i, v in enumerate(ck["velocity"])})
    out.update({f"slice.{i}": v for i, v in ck["slices"].items()})
    return out


def compare(a, b):
    (ca, ra), (cb, rb) = result(a), result(b)
    fa, fb = flat(ca), flat(cb)
    assert ca["step"] == cb["step"] == 60 and fa.keys() == fb.keys()
    bad = [k for k in fa if not torch.equal(fa[k], fb[k])]
    assert not bad, f"{a} vs {b}: {len(bad)} tensors differ, e.g. {bad[:3]}"
    assert ra == rb, f"{a} vs {b}: logs differ\n{ra}\n{rb}"


for bits in ("float", "5"):
    # 1. two straight runs agree (otherwise exact resume cannot be expected)
    train(f"{bits}_straight", bits)
    train(f"{bits}_again", bits)
    compare(f"{bits}_straight", f"{bits}_again")
    print(f"PASS {bits}: repeated run is identical", flush=True)

    # 2. clean stop at step 30, then resume
    train(f"{bits}_stop", bits, "--stop-after", "30")
    train(f"{bits}_stop", bits)
    compare(f"{bits}_straight", f"{bits}_stop")
    print(f"PASS {bits}: stop at 30 + resume == straight run", flush=True)

    # 3. hard kill (SIGKILL) after the second log line, then resume
    p = subprocess.Popen(cmd(f"{bits}_kill", bits), stdout=subprocess.PIPE, text=True)
    for _ in range(2):
        p.stdout.readline()
    p.send_signal(signal.SIGKILL)
    p.wait()
    killed_at = torch.load(os.path.join(work, f"{bits}_kill", "checkpoint.pt"))["step"]
    assert p.returncode == -signal.SIGKILL and killed_at < 60, (p.returncode, killed_at)
    train(f"{bits}_kill", bits)
    compare(f"{bits}_straight", f"{bits}_kill")
    print(f"PASS {bits}: SIGKILL (checkpoint at {killed_at}) + resume == straight run", flush=True)

# 4. changed settings are refused
r = subprocess.run(cmd("5_stop", "5", "--lr", "0.01"), capture_output=True, text=True)
assert r.returncode != 0 and "settings differ" in r.stderr, r.stderr
print("PASS resume with different settings is refused")
