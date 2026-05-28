import asyncio
import json
import logging
import os
import threading
import time
import uuid

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from agents.fallback_agent import FallbackAgent
from agents.qa_agent import QAAgent
from graph.state import AgentState
from graph.workflow import build_workflow
from graph.workflow_logger import (
    create_logger,
    get_logger,
    remove_logger,
)
from registry.skill_registry import SkillRegistry
from skills.classify_text import ClassifyTextSkill
from skills.extract_news import ExtractNewsSkill
from skills.save_excel import SaveExcelSkill
from skills.summary import SummarySkill

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App Initialization
# ---------------------------------------------------------------------------

app = FastAPI(title="Multi-Agent Workflow System", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state store (thread-safe)
workflows: dict = {}
workflows_lock = threading.Lock()

# Build and compile the LangGraph workflow
graph = build_workflow()

# Register all skills and agents into the registry
SkillRegistry.register(ClassifyTextSkill())
SkillRegistry.register(ExtractNewsSkill())
SkillRegistry.register(SummarySkill())
SkillRegistry.register(SaveExcelSkill())
SkillRegistry.register(QAAgent())
SkillRegistry.register(FallbackAgent())

logger.info(f"Registered skills: {SkillRegistry.list_skills()}")

# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


class WorkflowRequest(BaseModel):
    text: str

# ---------------------------------------------------------------------------
# Background Workflow Runner
# ---------------------------------------------------------------------------


def run_workflow_sync(workflow_id: str, input_text: str):
    """Execute the LangGraph workflow in a background thread."""
    logger.info(f"[{workflow_id}] Workflow started")

    wf_logger = create_logger(workflow_id)
    wf_logger.add("system", "Workflow initialised")
    wf_logger.add("system", f"Input text: {input_text[:80]}...")

    initial_state: AgentState = {
        "input_text": input_text,
        "workflow_id": workflow_id,
        "task_type": "",
        "news_data": {},
        "summary": "",
        "excel_path": "",
        "qa_answer": "",
        "fallback_response": "",
        "retry_count": 0,
        "error": "",
        "current_node": "",
        "workflow_status": "running",
        "output_json": {},
    }

    with workflows_lock:
        workflows[workflow_id] = dict(initial_state)
        workflows[workflow_id]["workflow_status"] = "running"

    try:
        result = graph.invoke(initial_state)

        with workflows_lock:
            workflows[workflow_id].update(result)
            workflows[workflow_id]["workflow_status"] = "completed"

        wf_logger.add("system", "Workflow completed successfully")
        logger.info(f"[{workflow_id}] Workflow completed successfully")

    except Exception as e:
        logger.exception(f"[{workflow_id}] Workflow failed")
        with workflows_lock:
            workflows[workflow_id]["workflow_status"] = "failed"
            workflows[workflow_id]["error"] = str(e)
        wf_logger.add("system", f"Workflow failed: {e}", level="error")

    # Persist logs into state for late polling
    with workflows_lock:
        workflows[workflow_id]["logs"] = wf_logger.get_all()

    remove_logger(workflow_id)

# ---------------------------------------------------------------------------
# REST Endpoints
# ---------------------------------------------------------------------------


@app.on_event("startup")
async def startup():
    os.makedirs("output", exist_ok=True)
    logger.info("Output directory ready")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "registered_skills": SkillRegistry.list_skills(),
    }


@app.post("/run_workflow")
async def run_workflow(req: WorkflowRequest):
    workflow_id = str(uuid.uuid4())
    thread = threading.Thread(
        target=run_workflow_sync,
        args=(workflow_id, req.text),
        daemon=True,
    )
    thread.start()
    return {"workflow_id": workflow_id, "status": "started"}


@app.get("/get_state/{workflow_id}")
async def get_state(workflow_id: str):
    with workflows_lock:
        if workflow_id not in workflows:
            raise HTTPException(status_code=404, detail="Workflow not found")
        state = dict(workflows[workflow_id])

    # Serialisable response
    return {
        "workflow_id": workflow_id,
        "status": state.get("workflow_status", "unknown"),
        "current_node": state.get("current_node", ""),
        "task_type": state.get("task_type", ""),
        "news_data": state.get("news_data", {}),
        "summary": state.get("summary", ""),
        "excel_path": state.get("excel_path", ""),
        "qa_answer": state.get("qa_answer", ""),
        "fallback_response": state.get("fallback_response", ""),
        "output_json": state.get("output_json", {}),
        "error": state.get("error", ""),
        "retry_count": state.get("retry_count", 0),
    }


@app.get("/stream/{workflow_id}")
async def stream_workflow(workflow_id: str):
    """SSE endpoint that streams workflow logs and state updates."""

    async def event_generator():
        last_log_count = 0

        while True:
            wf_logger = get_logger(workflow_id)

            with workflows_lock:
                state = workflows.get(workflow_id, {})

            if wf_logger:
                new_logs, total = wf_logger.get_logs(last_log_count)
                last_log_count = total
            else:
                new_logs = []

            status = state.get("workflow_status", "running")

            payload = {
                "type": "update",
                "status": status,
                "new_logs": new_logs,
                "state": {
                    "current_node": state.get("current_node", ""),
                    "task_type": state.get("task_type", ""),
                    "workflow_status": status,
                    "summary": state.get("summary", ""),
                    "qa_answer": state.get("qa_answer", ""),
                    "fallback_response": state.get("fallback_response", ""),
                    "excel_path": state.get("excel_path", ""),
                    "output_json": state.get("output_json", {}),
                    "error": state.get("error", ""),
                    "retry_count": state.get("retry_count", 0),
                },
            }

            yield f"data: {json.dumps(payload)}\n\n"

            if status in ("completed", "failed"):
                break

            await asyncio.sleep(0.3)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/download/{workflow_id}")
async def download_excel(workflow_id: str):
    with workflows_lock:
        if workflow_id not in workflows:
            raise HTTPException(status_code=404, detail="Workflow not found")
        excel_path = workflows[workflow_id].get("excel_path", "")

    if not excel_path or not os.path.exists(excel_path):
        raise HTTPException(status_code=404, detail="Excel file not found or not yet generated")

    filename = os.path.basename(excel_path)
    return FileResponse(excel_path, filename=filename)

# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
