"""Run a job list: one experiment per line, several at a time, on CPUs or GPUs.

usage: python scripts/run_jobs.py experiments/jobs/<family>.txt [--workers 8] [--gpus 0,1] [--retries 2]

Every line of a job list is the argument string of one call of an experiment script (script name and its arguments,
including --out <file>.json); the scripts are started from experiments/ with the current Python interpreter, so the
results land in runs/ at the repository root. A job whose result file already holds its last epoch is skipped, and a
job that stops early is started again, at most --retries times. With --gpus the jobs are spread over the listed
devices; without it they run on the CPU.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "experiments")


def out_of(cmd):
    a = shlex.split(cmd)
    return os.path.normpath(os.path.join(EXP, a[a.index("--out") + 1])) if "--out" in a else None


def finished(cmd):
    out = out_of(cmd)
    try:
        D = json.load(open(out))
        return D["log"][-1]["epoch"] == D["args"]["epochs"]
    except Exception:
        return False


def takes_device(script):
    try:
        return "'--device'" in open(os.path.join(EXP, script)).read()
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gpus", default="", help="comma-separated device ids; empty runs on the CPU")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2, help="BLAS threads per job")
    a = ap.parse_args()
    jobs = [l.strip() for l in open(a.jobs) if l.strip() and not l.startswith("#")]
    gpus = [g for g in a.gpus.split(",") if g]
    tries = {j: 0 for j in jobs}
    logs = os.path.join(ROOT, "runs", "logs")
    os.makedirs(logs, exist_ok=True)
    running = []
    while jobs or running:
        alive = []
        for p, cmd, dev in running:
            if p.poll() is None:
                alive.append((p, cmd, dev))
            elif not finished(cmd) and tries[cmd] <= a.retries:
                jobs.append(cmd)
                print(time.strftime("%H:%M:%S"), "again", cmd[:110], flush=True)
        running = alive
        while jobs and len(running) < a.workers:
            cmd = jobs.pop(0)
            if finished(cmd):
                continue
            tries[cmd] += 1
            out = out_of(cmd)
            if out:
                os.makedirs(os.path.dirname(out), exist_ok=True)
            dev = gpus[len(running) % len(gpus)] if gpus else None
            env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads),
                       CUDA_VISIBLE_DEVICES=dev if dev is not None else "")
            name = os.path.splitext(os.path.basename(out or "job"))[0]
            log = open(os.path.join(logs, name + ".log"), "w")
            args = shlex.split(cmd)
            if dev is None and takes_device(args[0]) and "--device" not in args:
                args += ["--device", "cpu"]
            p = subprocess.Popen([sys.executable] + args, cwd=EXP, env=env, stdout=log, stderr=subprocess.STDOUT)
            running.append((p, cmd, dev))
            print(time.strftime("%H:%M:%S"), "start", dev or "cpu", cmd[:110], flush=True)
        time.sleep(5)
    print("all jobs finished", flush=True)


if __name__ == "__main__":
    main()
