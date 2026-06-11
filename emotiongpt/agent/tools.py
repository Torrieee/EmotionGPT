"""Agent tool definitions with JSON schemas."""

TOOL_SCHEMAS = [
    {
        "name": "perceive",
        "description": "Run a single modality encoder and return an interpretable digest.",
        "parameters": {
            "type": "object",
            "properties": {
                "modality": {"type": "string",
                             "enum": ["audio", "video", "face", "text"]},
            },
            "required": ["modality"],
        },
    },
    {
        "name": "reason",
        "description": "Produce a structured 3-stage rationale (recognition/evidence/strategy).",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "audit",
        "description": "Verify the evidence chain; returns pass/fail and issues.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "repair",
        "description": "Fix audit failures by re-attributing evidence or adding missing items.",
        "parameters": {
            "type": "object",
            "properties": {
                "issues": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["issues"],
        },
    },
    {
        "name": "recommend_strategy",
        "description": "Generate an interaction strategy from the top recognised emotion.",
        "parameters": {"type": "object", "properties": {}},
    },
]
