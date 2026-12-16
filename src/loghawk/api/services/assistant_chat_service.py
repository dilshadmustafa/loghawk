"""Shared authenticated assistant chat for Web UI and Hawk Console."""
from fastapi import HTTPException
from loghawk.api.services import task_store2 as task_store, rca_profiles
from loghawk.llm import get_llm_client
import loghawk.config as config

def chat(chat_messages: list[dict], userid: str, *, origin_software: str,
         review_arguments: bool = False, redact_evidence: bool = True,
         investigation_id: str | None = None, mode: str | None = None,
         model: str | None = None, reasoning_model: str | None = None,
         rawlog_correlation_model: str | None = None,
         request_id: str | None = None, skill_names: list[str] | None = None,
         prompt_set_id: str | None = None, prompt_set_revision_id: str | None = None,
         prompt_set_source_request_id: str | None = None,
         rawlog_correlation_skill_names: list[str] | None = None,
         skill_selections: list[dict] | None = None,
         rawlog_correlation_skill_selections: list[dict] | None = None) -> dict:
    if any(value is not None for value in (prompt_set_id, prompt_set_revision_id, prompt_set_source_request_id)) and not config.LH_LLM_TOOL_CALLING_ENABLED:
        raise HTTPException(status_code=422, detail="Enable LLM tool calling to use a saved Prompt Set.",
                            headers={"X-LogHawk-Execution": "not-started"})
    if (skill_names or rawlog_correlation_skill_names or skill_selections is not None
            or rawlog_correlation_skill_selections is not None) and not config.LH_LLM_TOOL_CALLING_ENABLED:
        raise HTTPException(status_code=422, detail="Enable LLM tool calling to activate investigation skills.",
                            headers={"X-LogHawk-Execution": "not-started"})
    if investigation_id and not config.LH_LLM_TOOL_CALLING_ENABLED:
        raise HTTPException(status_code=422, detail="Enable LLM tool calling to use investigation context.",
                            headers={"X-LogHawk-Execution": "not-started"})
    if config.LH_LLM_TOOL_CALLING_ENABLED:
        from loghawk.api.services import collector_tool_service, collector_tool_store
        try:
            return collector_tool_service.start(
                chat_messages, userid, origin_software=origin_software,
                review_arguments=review_arguments, redact_evidence=redact_evidence,
                investigation_id=investigation_id, mode=mode, model=model,
                reasoning_model=reasoning_model,
                rawlog_correlation_model=rawlog_correlation_model, request_id=request_id,
                skill_names=skill_names, prompt_set_id=prompt_set_id,
                rawlog_correlation_skill_names=rawlog_correlation_skill_names,
                skill_selections=skill_selections,
                rawlog_correlation_skill_selections=rawlog_correlation_skill_selections,
                prompt_set_revision_id=prompt_set_revision_id,
                prompt_set_source_request_id=prompt_set_source_request_id,
            )
        except collector_tool_store.RequestConflict:
            raise
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc), headers={"X-LogHawk-Execution": "not-started"}) from exc
        except collector_tool_service.ContextBudgetError as exc:
            raise HTTPException(status_code=422, detail=str(exc),
                                headers={"X-LogHawk-Execution": "not-started"}) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    selected_model = rca_profiles.resolve_model(model) if model is not None else None
    candidates = [selected_model] if selected_model else [config.LH_LLM_MODEL, *config.LH_LLM_FALLBACK_MODELS]
    last_error = None
    for model in dict.fromkeys(item for item in candidates if item):
        try:
            messages = list(chat_messages)
            latest_user_message = next(
                (item.get("content", "") for item in reversed(messages)
                 if item.get("role") == "user"),
                "",
            )
            matching_tasks = task_store.relevant_tasks(latest_user_message)
            if matching_tasks:
                details = []
                for task in matching_tasks:
                    artifact = task.get("latest_artifact") or {}
                    approval = "none" if artifact.get("version") is None else (
                        "approved" if artifact.get("approved") else "not approved"
                    )
                    enabled = "enabled" if artifact.get("enabled") else "disabled"
                    details.append(
                        f"- name={task['name']}; description={task.get('description', '')}; "
                        f"category={task.get('category', '')}; kind={task.get('task_kind', 'general')}; "
                        f"type={task.get('artifact_type', '')}; policy={task.get('execution_policy', 'manual')}; "
                        f"latest_version={artifact.get('version', 'none')}; "
                        f"approval_status={approval}; enabled_status={enabled}"
                    )
                messages.insert(0, {
                    "role": "system",
                    "content": (
                        "Potentially relevant saved LogHawk Tasks are listed below. Use them to answer "
                        "questions about existing tasks or to recommend a suitable task. Do not claim "
                        "to run, approve, enable, or modify a task. State its execution policy and "
                        "latest-version approval/enabled status when relevant.\n" + "\n".join(details)
                    ),
                })
            response = get_llm_client().complete(
                messages, model=model, temperature=0.3
            )
            return {"response": response}
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Configured LLM request failed: {last_error}")

