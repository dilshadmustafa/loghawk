"""Direct background coordination using the existing shared task runners."""
from __future__ import annotations

from datetime import datetime, UTC
import logging
from time import monotonic, sleep

from loghawk.api.services import remediation_execution_runner as runner
from loghawk.api.services import remediation_execution_store as store

LOG = logging.getLogger(__name__)


def _perform(execution_id, token, step_id, kind, index=0):
    claim = store.claim_action(execution_id,token,step_id,kind,index)
    if claim["cached"]:
        return claim["result"]
    binding = claim["action"]["binding"]
    try:
        runner.resolve(binding)
        runner.validate_arguments(binding["schema"],claim["arguments"])
    except (ValueError, PermissionError) as exc:
        return store.save_result(claim,{"status":"REJECTED","error":str(exc)},rejected=True)
    store.action_started(claim)
    try:
        result = runner.run(binding,claim["arguments"],claim["execution"]["userid"],
                            claim["id"],timeout=claim["timeout_seconds"])
    except Exception as exc:
        # An execution or audit error may follow an applied change. Never
        # rerun the task to recover its result or assert that no change occurred.
        LOG.error("Remediation task outcome unconfirmed execution=%s action=%s error_type=%s",
                  execution_id,claim["id"],type(exc).__name__)
        result = {"status":"FAILED","error_type":"ExecutionOutcomeUnconfirmed",
                  "summary":"Inspect the saved Task Run ID and target; execution outcome is unconfirmed."}
    predicate = None
    if kind == "verification":
        predicate = (runner.evaluate(result.get("data"),claim["predicate"])
                     if result.get("status")=="COMPLETED"
                     else {"passed":False,"reason":"Verification collector did not complete."})
    # Lock recovery replays only this short write, never the subprocess.
    return store.save_result(claim,result,predicate)


def _wait(execution_id, token, seconds):
    end = monotonic() + seconds
    while True:
        execution = store.check_active(execution_id,token)
        remaining = (datetime.fromisoformat(execution["lease_expires_at"])-datetime.now(UTC)).total_seconds()
        if remaining < store.LEASE_SECONDS/3:
            store.renew(execution_id,token)
        delay = end-monotonic()
        if delay <= 0:
            return
        sleep(min(10,delay))


def run(execution_id):
    """BackgroundTasks invokes this in its thread pool after the response."""
    token = None
    try:
        scope = store.claim(execution_id)
        if scope is None:
            return
        token = scope["worker_token"]
        for step_id in scope["step_ids"]:
            store.check_active(execution_id,token)
            if scope["operation"] != "verify":
                kind = "rollback" if scope["operation"]=="rollback" else "remediation"
                result = _perform(execution_id,token,step_id,kind)
                if result["status"] != "COMPLETED":
                    return store.finish(execution_id,token,"PAUSED",
                        "The action failed or was rejected. Inspect its saved result and Task Run ID before further execution.")
            if scope["operation"]=="rollback" or scope["mode"]=="dry_run":
                continue
            info = store.verification_info(execution_id,token,step_id)
            if not info["requested"]:
                continue
            if info["count"] < 1:
                raise ValueError("No reviewed verification checks are available.")
            _wait(execution_id,token,info["wait_seconds"])
            for index in range(info["count"]):
                result = _perform(execution_id,token,step_id,"verification",index)
                if result["status"]!="COMPLETED" or not result.get("passed"):
                    store.finish_step(execution_id,token,step_id)
                    return store.finish(execution_id,token,"PAUSED",
                        "Recovery verification did not pass. Inspect its measurements; retry verification without repeating the mutation.")
            if not store.finish_step(execution_id,token,step_id):
                return store.finish(execution_id,token,"PAUSED",
                    "Not every reviewed verification predicate passed.")
        status = ("PREVIEW_COMPLETED" if scope["mode"]=="dry_run" else
                  "ROLLED_BACK" if scope["operation"]=="rollback" else "COMPLETED")
        unverified = [key for key in scope["step_ids"]
                      if not next(item for item in scope["snapshot"]["plan"]["steps"]
                                  if item["step_id"] == key).get("verification_requested", True)]
        reason = ("Preview completed; no recovery claim." if scope["mode"]=="dry_run" else
                  "Rollback task completed; application health requires separate observation."
                  if scope["operation"]=="rollback" else
                  "Selected steps completed; verification was not requested. Recovery has not been verified."
                  if len(unverified) == len(scope["step_ids"]) else
                  "Selected steps completed; selected verification predicates passed. Verification was not requested for: " + ", ".join(unverified)
                  if unverified else
                  "Selected steps completed and their reviewed verification predicates passed.")
        return store.finish(execution_id,token,status,reason)
    except Exception as exc:
        LOG.error("Remediation execution paused execution=%s error_type=%s",
                  execution_id,type(exc).__name__)
        try:
            reason = (str(exc) if isinstance(exc,(ValueError,PermissionError,store.plans.DatabaseBusy))
                      else "Execution was interrupted. Inspect saved action status and Task Run IDs; unconfirmed changes are not replayed.")
            return store.finish(execution_id,token,"PAUSED",reason)
        except Exception as saving:
            LOG.error("Remediation pause could not be saved execution=%s error_type=%s; lease recovery will retain interruption",
                      execution_id,type(saving).__name__)
