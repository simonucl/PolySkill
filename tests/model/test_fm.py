import os, pytest
from polyskill.model import FoundationModel

def test_construct_from_kwargs():
    fm = FoundationModel(provider="openai", name="gpt-4.1", temperature=0.1, max_tokens=64)
    assert fm.provider == "openai" and fm.name == "gpt-4.1"

def test_resolve_litellm_model_string():
    assert FoundationModel(provider="openai", name="gpt-4.1")._model_string() == "gpt-4.1"
    assert FoundationModel(provider="anthropic", name="claude-3-7-sonnet-20250219")._model_string() == "anthropic/claude-3-7-sonnet-20250219"
    fm = FoundationModel(provider="local", name="qwen3-coder-480b-a35b")
    assert fm._model_string().startswith("openai/")  # OpenAI-compatible base_url path

def test_messages_from_prompt_and_images(tmp_path):
    fm = FoundationModel(provider="openai", name="gpt-4.1")
    msgs = fm._build_messages(prompt="hi", images=None)
    assert msgs[-1]["role"] == "user"

@pytest.mark.llm
@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="needs OPENAI_API_KEY")
def test_generate_openai_real():
    fm = FoundationModel(provider="openai", name="gpt-4.1", max_tokens=8, temperature=0)
    out = fm.generate(prompt="Reply with the single word: pong")
    assert isinstance(out, str) and len(out) > 0
