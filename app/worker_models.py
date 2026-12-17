"""Allowlisted local role assignments. No implicit downloads or remote inference."""
AD_MODEL='qwen3.5:0.8b'
UNDERSTANDING_MODEL='qwen3:1.7b'
EDITOR_MODEL='qwen3:4b-instruct-2507-q4_K_M'
ADVANCED_MODEL='qwen3.5:4b'
DEFAULT_ROLES={'ads':AD_MODEL,'summary':UNDERSTANDING_MODEL,'topics':UNDERSTANDING_MODEL,'editor':EDITOR_MODEL}
REQUIRED_MODELS=tuple(dict.fromkeys(DEFAULT_ROLES.values()))
AI_MODELS=(*REQUIRED_MODELS,ADVANCED_MODEL)
LABELS={AD_MODEL:'Qwen3.5 0.8B · Content cleaner',UNDERSTANDING_MODEL:'Qwen3 1.7B · Summary and chapters',EDITOR_MODEL:'Qwen3 4B Instruct · Editor',ADVANCED_MODEL:'Qwen3.5 4B · Advanced fallback / vision'}
