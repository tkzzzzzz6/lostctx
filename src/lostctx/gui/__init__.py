"""S7 GUI replication helpers (MemoryGenericAgent flags isolation + BrowserGym task registration)."""

from .browsergym_tasks import (
    GUI_MEMORY_REF_INSTRUCTION,
    MemoryGenericAgent,
    WorkSuiteGUITaskConfig,
    WorkSuiteSelfAuthTask,
    build_memory_extra_instructions,
    extract_cited_mem_ids,
    register_s7_tasks,
)

__all__ = [
    "GUI_MEMORY_REF_INSTRUCTION",
    "MemoryGenericAgent",
    "WorkSuiteGUITaskConfig",
    "WorkSuiteSelfAuthTask",
    "build_memory_extra_instructions",
    "extract_cited_mem_ids",
    "register_s7_tasks",
]
