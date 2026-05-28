import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class SkillRegistry:
    _skills: Dict[str, Any] = {}

    @classmethod
    def register(cls, skill) -> None:
        cls._skills[skill.name] = skill
        logger.info(f"Registered skill/agent: {skill.name}")

    @classmethod
    def get(cls, name: str) -> Optional[Any]:
        return cls._skills.get(name)

    @classmethod
    def list_skills(cls) -> list:
        return list(cls._skills.keys())

    @classmethod
    def execute(cls, name: str, state: dict) -> dict:
        skill = cls.get(name)
        if not skill:
            raise ValueError(f"Skill/Agent not found: {name}")
        return skill.execute(state)
