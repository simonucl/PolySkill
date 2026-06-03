import types

from polyskill.agents.agent import hsm_agent


def test_hsm_get_action_stubbed(monkeypatch):
    # stub FoundationModel.generate everywhere it's used
    from polyskill.model import fm

    monkeypatch.setattr(
        fm.FoundationModel,
        "generate",
        lambda self, **kw: "<action>click('5')</action>",
    )
    agent = hsm_agent.HsmV3ASIAgent(
        model_configs={"main": {"provider": "openai", "name": "gpt-4.1"}},
        actions="custom",
        action_file_path=None,
    )
    agent.reset(goal="click the button", html=None, screenshot=None)
    obs = {
        "goal": "click the button",
        "axtree_txt": "button 'OK' [5]",
        "screenshot": None,
        "last_action_error": "",
    }
    action, info = agent.get_action(obs)
    assert isinstance(action, str) and isinstance(info, dict)
    assert hasattr(agent, "action_set") and hasattr(agent.action_set, "to_python_code")


def test_hsm_executor_degrades_to_noop(monkeypatch):
    from polyskill.model import fm

    # Model returns garbage with no <action> tag -> extract returns it; but if
    # the model raises, the executor must degrade to noop().
    def _boom(self, **kw):
        raise RuntimeError("model down")

    monkeypatch.setattr(fm.FoundationModel, "generate", _boom)
    agent = hsm_agent.HsmV3ASIAgent(
        model_configs={"main": {"provider": "openai", "name": "gpt-4.1"}},
        action_file_path=None,
    )
    obs = {"goal": "do something", "axtree_txt": "x", "last_action_error": ""}
    action, info = agent.get_action(obs)
    assert action == "noop()"
    assert isinstance(info, dict)
