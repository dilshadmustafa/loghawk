"""Operate the sustained Kind lab and preserve bounded, immutable S3 batches."""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

import export_evidence as evidence

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NAMESPACE = "loghawk-demo"
ENV_NAMES = ("DEMO_PERSISTENT_FAULT_MODE", "DEMO_PERSISTENT_FAULT_UNTIL_UTC",
             "DEMO_PERSISTENT_FAULT_SCENARIO")


def now():
    return dt.datetime.now(dt.timezone.utc)


def stamp(value):
    return value.isoformat().replace("+00:00", "Z")


def command(args, *, timeout=120, input_text=None):
    result = subprocess.run(args, input=input_text, capture_output=True, text=True,
                            timeout=timeout, check=False)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout or "Command failed")[-4000:])
    return result.stdout


def kube(context, *args, timeout=120, input_text=None):
    return command(["kubectl", "--context", context, "--request-timeout=30s",
                    "-n", NAMESPACE, *args], timeout=timeout, input_text=input_text)


def guard(context):
    namespace = json.loads(kube(context, "get", "namespace", NAMESPACE, "-o", "json"))
    if namespace["metadata"].get("labels", {}).get("app.kubernetes.io/part-of") != "loghawk-incident-demo":
        raise RuntimeError("Refusing to modify a namespace not owned by this demo")


def deployment(context):
    return json.loads(kube(context, "get", "deployment/payment-service", "-o", "json"))


def settings(context):
    container = next(c for c in deployment(context)["spec"]["template"]["spec"]["containers"] if c["name"] == "app")
    return {e["name"]: e.get("value", "") for e in container.get("env", []) if e["name"] in ENV_NAMES}


def stop(context):
    guard(context)
    if settings(context):
        print(kube(context, "set", "env", "deployment/payment-service", *[key+"-" for key in ENV_NAMES]), flush=True)
        print(kube(context, "rollout", "status", "deployment/payment-service", "--timeout=120s", timeout=150), flush=True)
    print("Persistent payment fault cleared. Normal traffic continues.", flush=True)


def status(context):
    guard(context)
    config = settings(context)
    until = config.get("DEMO_PERSISTENT_FAULT_UNTIL_UTC")
    remaining = max(0, (evidence.timestamp(until)-now()).total_seconds()) if until else 0
    print(json.dumps({"namespace": NAMESPACE, "context": context, "checked_at": stamp(now()),
                      "configuration": config, "configured_fault_active": bool(remaining and config.get(ENV_NAMES[0]) == "error"),
                      "remaining_hours": round(remaining/3600, 3)}, indent=2))


def check_storage(env_file):
    import boto3
    from botocore.config import Config
    from dotenv import dotenv_values
    values = dotenv_values(env_file)
    def setting(key, default=""):
        return os.environ.get(key, values.get(key) or default)
    required = ("LH_S3_ENDPOINT", "LH_S3_ACCESS_KEY_ID", "LH_S3_SECRET_ACCESS_KEY")
    if any(not setting(key) for key in required):
        raise ValueError("The repository .env must configure S3 endpoint and credentials")
    client = boto3.client("s3", endpoint_url=setting(required[0]),
                          aws_access_key_id=setting(required[1]), aws_secret_access_key=setting(required[2]),
                          region_name=setting("LH_S3_REGION", "us-east-1"),
                          config=Config(connect_timeout=5, read_timeout=15,
                                        retries={"max_attempts": 1}, s3={"addressing_style": "path"}))
    client.head_bucket(Bucket="loghawk-data")


class Run:
    def __init__(self, args):
        self.args = args
        self.run_id = now().strftime("%Y%m%dT%H%M%SZ")+"-"+uuid4().hex[:6]
        self.folder = args.run_dir or REPO/"data"/"kind-demo"/("sustained-"+self.run_id)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.state = {"simulation": True, "run_id": self.run_id, "context": args.context,
                      "namespace": NAMESPACE, "created_at": stamp(now()), "phase": "preparing",
                      "baseline_seconds": 300, "first_incident_seconds": 300,
                      "snapshot_seconds": 1800, "requested_fault_hours": args.hours,
                      "batch_s3_url": f"s3://loghawk-data/kind-demo-sustained-{self.run_id}/",
                      "exports": [], "gaps": [],
                      "notice": "Real demo request logs. No Stage B or Stage C output is fabricated."}
        self.save()

    def save(self):
        self.state["updated_at"] = stamp(now())
        temp = self.folder/"run-state.tmp"
        temp.write_text(json.dumps(self.state, indent=2)+"\n", encoding="utf-8")
        temp.replace(self.folder/"run-state.json")

    def phase(self, value):
        self.state["phase"] = value
        self.save()
        print(stamp(now()), value, flush=True)

    def wait(self, end, *, monitor=False):
        last_check = 0.0
        while now() < end:
            if monitor and time.monotonic()-last_check >= 60:
                try:
                    current = settings(self.args.context)
                except (RuntimeError, subprocess.TimeoutExpired) as exc:
                    self.state["last_monitor_error"] = str(exc)[:1000]
                else:
                    self.state.pop("last_monitor_error", None)
                    if current.get(ENV_NAMES[1]) != self.state["fault_expires_at"] or current.get(ENV_NAMES[0]) != "error":
                        raise InterruptedError("Persistent configuration was cleared or changed; no fault will be reapplied")
                last_check = time.monotonic()
            self.save()
            time.sleep(min(15, max(0, (end-now()).total_seconds())))

    def export(self, phase, start, end, batch):
        root = self.folder/"captures"
        command([sys.executable, str(HERE/"export_evidence.py"), "--phase", phase,
                 "--start", stamp(start), "--end", stamp(end), "--context", self.args.context,
                 "--output-dir", str(root), "--upload", "--batch-s3-url", batch,
                 "--env-file", str(self.args.env_file)], timeout=240)
        local = max(root.iterdir(), key=lambda p: p.stat().st_mtime_ns)
        self.state["exports"].append({"phase": phase, "start": stamp(start), "end": stamp(end),
                                      "batch_s3_url": batch, "local_folder": str(local)})
        self.save()
        print("Uploaded", phase, stamp(start), stamp(end), batch, flush=True)
        return local

    def run(self):
        context = self.args.context
        guard(context)
        for executable in ("docker", "kind", "kubectl"):
            if not shutil.which(executable):
                raise ValueError("Missing executable: "+executable)
        check_storage(self.args.env_file)
        if settings(context):
            raise ValueError("A persistent fault is already configured. Inspect sustained-status and stop it before starting another run")
        before = deployment(context)
        (self.folder/"payment-deployment-before.json").write_text(json.dumps(before, indent=2)+"\n", encoding="utf-8")
        image = "loghawk-incident-demo:sustained-"+self.run_id.lower()
        self.state["image"] = image
        self.save()
        command(["docker", "build", "--tag", image, "--file", str(HERE/"Dockerfile"), str(HERE)], timeout=600)
        cluster = context.removeprefix("kind-")
        command(["kind", "load", "docker-image", image, "--name", cluster], timeout=300)
        kube(context, "set", "image", "deployment/payment-service", "app="+image)
        kube(context, "rollout", "status", "deployment/payment-service", "--timeout=120s", timeout=150)
        kube(context, "exec", "-i", "deployment/order-service", "--", "python", "/app/app.py",
             "control", "--scenario", "normal", input_text=(HERE/"scenarios.json").read_text(encoding="utf-8"))
        kube(context, "scale", "deployment/traffic-generator", "--replicas=1")
        kube(context, "rollout", "status", "deployment/traffic-generator", "--timeout=120s", timeout=150)
        baseline_start = now()
        self.state["baseline_start"] = stamp(baseline_start)
        self.phase("collecting_normal_baseline")
        baseline_end = baseline_start+dt.timedelta(seconds=300)
        self.wait(baseline_end)
        train = self.export("train", baseline_start, baseline_end, self.state["batch_s3_url"])
        self.state["train_local_folder"] = str(train)
        if settings(context):
            raise ValueError("Persistent settings changed during baseline collection; refusing to replace them")
        fault_start = now()
        fault_end = fault_start+dt.timedelta(hours=self.args.hours)
        self.state["fault_configured_at"] = stamp(fault_start)
        self.state["fault_expires_at"] = stamp(fault_end)
        self.phase("activating_payment_fault")
        kube(context, "set", "env", "deployment/payment-service", ENV_NAMES[0]+"=error",
             ENV_NAMES[1]+"="+stamp(fault_end), ENV_NAMES[2]+"=payment-errors-sustained")
        kube(context, "rollout", "status", "deployment/payment-service", "--timeout=120s", timeout=150)
        raw_start = now()
        self.state["first_incident_window_start"] = stamp(raw_start)
        self.phase("collecting_first_incident_window")
        raw_end = raw_start+dt.timedelta(seconds=300)
        self.wait(raw_end, monitor=True)
        self.export("raw", raw_start, raw_end, self.state["batch_s3_url"])
        self.state["first_dataset_ready_at"] = stamp(now())
        self.phase("dataset_ready_archiving")
        print("FIRST DATASET READY:", self.state["batch_s3_url"], flush=True)
        while now() < fault_end:
            # After sleep/outage, record the missed interval and attempt a recent bounded window.
            recent = now()-dt.timedelta(seconds=1800)
            if recent > raw_end:
                self.state["gaps"].append({"start": stamp(raw_end), "end": stamp(recent),
                                           "reason": "Capture helper was suspended or delayed"})
                raw_end = recent
            window_start = raw_end
            window_end = min(window_start+dt.timedelta(seconds=1800), fault_end)
            self.wait(window_end, monitor=True)
            batch = self.state["batch_s3_url"].rstrip("/")+"-"+window_end.strftime("%Y%m%dT%H%M%SZ")+"/"
            try:
                self.export("raw", window_start, window_end, batch)
                evidence.upload([*train.glob("*.jsonl"), train/"export_manifest.json"], batch, "train", self.args.env_file)
            except Exception as exc:
                self.state["gaps"].append({"start": stamp(window_start), "end": stamp(window_end), "reason": str(exc)[:1000]})
                print("Snapshot gap:", str(exc)[:1000], flush=True)
                self.save()
            raw_end = window_end
        self.phase("fault_expired")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "status", "stop"])
    parser.add_argument("--context", default="kind-loghawk")
    parser.add_argument("--hours", type=int, default=168, choices=range(1, 169), metavar="1..168")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--env-file", type=Path, default=REPO/".env")
    args = parser.parse_args()
    if args.command == "status":
        status(args.context)
    elif args.command == "stop":
        stop(args.context)
    else:
        import fcntl
        parent = REPO/"data"/"kind-demo"
        parent.mkdir(parents=True, exist_ok=True)
        with (parent/"sustained-run.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("A sustained run is already active in this checkout") from exc
            run = Run(args)
            print("RUN STATE:", run.folder/"run-state.json", flush=True)
            try:
                run.run()
            except InterruptedError as exc:
                run.state["stop_reason"] = str(exc)
                run.phase("stopped_after_configuration_change")
            except Exception as exc:
                run.state["error"] = str(exc)[:2000]
                run.phase("failed")
                raise


if __name__ == "__main__":
    main()
