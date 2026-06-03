"""
PolySkill Agent Implementations

This package contains the core agent implementations for PolySkill:
- VLM-based agent: Vision-language model agent with skill induction
- LLM-based agent: Language model agent with chain-of-thought reasoning
"""

# NOTE: this is finalized in Phase 6 Section 4. The imports below depend on
# polyskill.agents.agent.hsm_agent which is created in Section 3; until then we
# guard them so submodules (utils, planner) remain importable.
try:  # pragma: no cover - finalized in Section 4
    from polyskill.agents.agent.vlm_based import HsmV3ASIAgentWithInduction as VLMAgent
    from polyskill.agents.agent.llm_based import BasicCoTFMAgent as LLMAgent

    __all__ = [
        "VLMAgent",
        "LLMAgent",
    ]
except Exception:  # noqa: BLE001
    __all__ = []
