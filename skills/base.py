from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseSkill(ABC):
    name: str = ""

    @abstractmethod
    def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the skill and return state updates."""
        ...


class BaseAgent(ABC):
    name: str = ""

    @abstractmethod
    def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the agent and return state updates."""
        ...
