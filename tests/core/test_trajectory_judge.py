import pytest
from polyskill.core.judge.trajectory_judge import TrajectoryJudge


def test_extract_success_parsing():
    j = TrajectoryJudge({"provider": "openai", "name": "gpt-4.1", "temperature": 0})
    assert j._extract_success_from_evaluation("Thoughts: looks done\nStatus: success") is True
    assert j._extract_success_from_evaluation("Thoughts: nope\nStatus: failure") is False
