"""Tests for online_hook helper functions (Task 4.4)."""
import pytest
import polyskill.core.online_hook as _hook_mod

from polyskill.core.online_hook import (
    get_skill_inducer,
    get_current_skills,
    get_skills_summary,
    process_task_for_skills_sync,
)


@pytest.fixture(autouse=True)
def reset_singleton():
    """Reset the module-level singleton between tests to avoid cross-pollution."""
    _hook_mod._skill_inducer_instance = None
    yield
    _hook_mod._skill_inducer_instance = None


def test_hook_helpers(tmp_path):
    sp = str(tmp_path / "skills")
    ind = get_skill_inducer(storage_path=sp)
    assert ind is not None
    assert isinstance(get_current_skills(sp), list)
    assert isinstance(get_skills_summary(sp), str)
    # non-existent trajectory must return None, not raise
    out = process_task_for_skills_sync(
        trajectory_path=str(tmp_path / "nope"),
        task="t",
        reward=0.0,
        skill_config={"enabled": True},
    )
    assert out is None


def test_get_skill_inducer_returns_simple_inducer(tmp_path):
    from polyskill.core.simple_inducer import SimpleSkillInducer

    sp = str(tmp_path / "skills")
    ind = get_skill_inducer(storage_path=sp)
    assert isinstance(ind, SimpleSkillInducer)


def test_get_current_skills_empty(tmp_path):
    sp = str(tmp_path / "skills_empty")
    skills = get_current_skills(sp)
    assert skills == []


def test_get_skills_summary_no_skills(tmp_path):
    sp = str(tmp_path / "skills_empty")
    summary = get_skills_summary(sp)
    assert isinstance(summary, str)
    # Should mention 'No skills' or be otherwise non-empty
    assert len(summary) > 0


def test_process_task_disabled(tmp_path):
    out = process_task_for_skills_sync(
        trajectory_path=str(tmp_path / "irrelevant"),
        task="anything",
        reward=1.0,
        skill_config={"enabled": False},
    )
    assert out is None


def test_process_task_missing_trajectory(tmp_path):
    out = process_task_for_skills_sync(
        trajectory_path=str(tmp_path / "does_not_exist.json"),
        task="some task",
        reward=1.0,
        skill_config={"enabled": True},
    )
    assert out is None
