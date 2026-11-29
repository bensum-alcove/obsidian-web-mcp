"""Central, explicit read/mutation classification for every registered MCP tool.

This is the single source of truth for which tools are safe to expose on a
read-only deployment (VAULT_ACCESS_MODE=read_only, e.g. cb-brain-marketing-ro).
A tool name with no entry here is a build-time error, not a silent gap: every
`@tool_gate(...)` call site in server.py runs through `classify()`, which
raises if the name is unlisted -- so an unclassified tool (including one added
in the future) fails server startup in *every* access mode rather than
silently appearing in a read-only deployment. This is deliberately not a
name-prefix/substring heuristic (e.g. "starts with vault_" or "doesn't say
write") -- classification is a fixed, reviewed table.
"""

from enum import Enum

from .tool_profiles import TOOL_CLASSES, ToolClass


class AccessClass(str, Enum):
    READ = "read"
    MUTATION = "mutation"


VALID_ACCESS_MODES = ("full", "read_only")

# Preserve the existing instance ceiling, including these three BO reads.
_BO_READS = {"bo_validate_build_graph", "bo_authoring_context", "bo_authoring_job"}
TOOL_ACCESS_CLASS: dict[str, AccessClass] = {
    name: (
        AccessClass.READ
        if category is ToolClass.READ or name in _BO_READS else AccessClass.MUTATION
    )
    for category, names in TOOL_CLASSES.items()
    for name in names
}


def classify(name: str) -> AccessClass:
    """Look up a tool's access class. Raises if unclassified -- fail closed."""
    try:
        return TOOL_ACCESS_CLASS[name]
    except KeyError as exc:
        raise RuntimeError(
            f"Tool {name!r} has no entry in access_control.TOOL_ACCESS_CLASS. "
            "Every MCP tool must be explicitly classified read/mutation before "
            "registration -- add it to the table before deploying."
        ) from exc


def should_register(name: str, access_mode: str) -> bool:
    """Whether `name` should be registered on the live MCP tool surface for
    `access_mode`. Fail closed: an unrecognized access_mode raises rather than
    silently defaulting to the more permissive "full" behavior.
    """
    if access_mode not in VALID_ACCESS_MODES:
        raise RuntimeError(
            f"Unknown VAULT_ACCESS_MODE={access_mode!r}; expected one of {VALID_ACCESS_MODES}."
        )
    access_class = classify(name)
    if access_mode == "full":
        return True
    return access_class is AccessClass.READ
