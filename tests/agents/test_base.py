from polyskill.agents.base import Agent, BasicFMAgent


class _StubModel:
    def generate(self, **kw):
        return "<action>click('7')</action>"


def test_basic_fm_agent_extract():
    a = BasicFMAgent(model=_StubModel())
    assert a.extract_action(a.act(prompt="x")) == "click('7')"


def test_basic_fm_agent_extract_plain_text():
    class _PlainModel:
        def generate(self, **kw):
            return "  click('3')  "

    a = BasicFMAgent(model=_PlainModel())
    assert a.extract_action(a.act(prompt="x")) == "click('3')"


def test_agent_get_action_not_implemented():
    import pytest

    agent = Agent()
    with pytest.raises(NotImplementedError):
        agent.get_action({})
