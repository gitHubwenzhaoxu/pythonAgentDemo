import threading
import time
from typing import Dict, List, Optional, Tuple


class WorkflowLogger:
    def __init__(self, workflow_id: str):
        self.workflow_id = workflow_id
        self._logs: List[dict] = []
        self._lock = threading.Lock()

    def add(self, node: str, message: str, level: str = "info") -> dict:
        entry = {
            "timestamp": time.time(),
            "node": node,
            "message": message,
            "level": level,
        }
        with self._lock:
            self._logs.append(entry)
        return entry

    def get_logs(self, since: int = 0) -> Tuple[List[dict], int]:
        with self._lock:
            return self._logs[since:], len(self._logs)

    def get_all(self) -> List[dict]:
        with self._lock:
            return list(self._logs)


_loggers: Dict[str, WorkflowLogger] = {}
_lock = threading.Lock()


def create_logger(workflow_id: str) -> WorkflowLogger:
    logger = WorkflowLogger(workflow_id)
    with _lock:
        _loggers[workflow_id] = logger
    return logger


def get_logger(workflow_id: str) -> Optional[WorkflowLogger]:
    with _lock:
        return _loggers.get(workflow_id)


def remove_logger(workflow_id: str):
    with _lock:
        _loggers.pop(workflow_id, None)


def add_log(workflow_id: str, node: str, message: str, level: str = "info"):
    logger = get_logger(workflow_id)
    if logger:
        logger.add(node, message, level)
