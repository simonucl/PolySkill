# PolySkill: Learning Generalizable Skills Through Polymorphic Abstraction

[![Paper](https://img.shields.io/badge/Paper-2510.15863-red?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2510.15863)
[![Python](https://img.shields.io/badge/python-3.9+-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](https://opensource.org/licenses/MIT)
[![GitHub](https://img.shields.io/badge/GitHub-PolySkill-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/simonucl/PolySkill)

Official implementation of **PolySkill**, a framework that enables web agents to learn generalizable and compositional skills through polymorphic abstraction.

**Authors:** Simon Yu(1), Gang Li(2), Weiyan Shi(1), Peng Qi(2)
(1) Northeastern University, (2) Uniphore

> **Paper:** [PolySkill: Learning Generalizable Skills Through Polymorphic Abstraction](https://arxiv.org/abs/2510.15863)

---

## 📰 News

**[2025-11-10]** 🎉 We are excited to release the PolySkill paper and code! Check out our [arXiv paper](https://arxiv.org/abs/2510.15863) and explore the [GitHub repository](https://github.com/simonucl/PolySkill).

---

## 🎯 Overview

PolySkill introduces a novel approach to web agent skill learning inspired by polymorphism in software engineering. By separating a skill's **abstract goal** (what it accomplishes) from its **concrete implementation** (how it's executed), PolySkill enables agents to:

- Learn skills that generalize across different websites
- Compose complex behaviors from simpler, reusable components
- Improve performance with 1.3-1.8x gains over existing methods
- Self-improve through autonomous exploration

## What's in this release

- **Clean-room harness** built on public [BrowserGym](https://github.com/ServiceNow/BrowserGym) + [litellm](https://github.com/BerriAI/litellm) — zero internal dependencies.
- **WebArena**: fully supported. You self-host the Dockerized sites and point the `WA_*` env vars at them (see [docs/WEBARENA.md](docs/WEBARENA.md)).
- **Mind2Web**: supported in the paper's live-execution setting. We provide the three test splits (cross-task 252 / cross-website 177 / cross-domain 912 tasks); you run them on the live web with your API keys, and success is measured by the GPT-4.1 WebJudge — exactly as in the paper (see [docs/MIND2WEB.md](docs/MIND2WEB.md)).
- All four paper models route through a single `FoundationModel` litellm client: GPT-4.1, Claude 3.7 Sonnet, Qwen3-Coder-480B-A35B, GLM-4.5.

---

## 📦 Installation

### Prerequisites

- Python 3.9+
- Chrome/Chromium browser
- An `OPENAI_API_KEY` and/or `ANTHROPIC_API_KEY`

### Quick Install

```bash
# Clone the repository (with baseline submodules)
git clone --recursive https://github.com/simonucl/PolySkill.git
cd PolySkill

# Create and activate a conda environment
conda create -n polyskill python=3.10 -y
conda activate polyskill

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .

# Install the Playwright browser used by BrowserGym
playwright install chromium
```

### Environment Variables

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

Key variables:

```bash
# Proprietary model providers
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key

# Open-source models (Qwen3-Coder / GLM-4.5) via SGLang or OpenRouter
POLYSKILL_OSS_API_BASE=http://localhost:30000/v1   # or https://openrouter.ai/api/v1
POLYSKILL_OSS_API_KEY=EMPTY                        # or your OpenRouter key
POLYSKILL_QWEN_SERVED_NAME=qwen3-coder-480b-a35b
POLYSKILL_GLM_SERVED_NAME=glm-4.5

# WebArena site URLs (see docs/WEBARENA.md)
WA_SHOPPING=http://localhost:7770
WA_SHOPPING_ADMIN=http://localhost:7780
WA_REDDIT=http://localhost:9999
WA_GITLAB=http://localhost:8023
WA_WIKIPEDIA=http://localhost:8888
WA_MAP=http://localhost:3000
WA_HOMEPAGE=http://localhost:4399
```

### Hosting Open-Source Models (Qwen3-Coder-480B-A35B, GLM-4.5)

For running experiments with **Qwen3-Coder-480B-A35B** and **GLM-4.5**, you need to host them locally using SGLang **before** starting experiments:

```bash
# Install SGLang
pip install --upgrade pip
pip install uv
uv pip install "sglang" --prerelease=allow

# Start Qwen3-Coder-480B-A35B server (runs on port 30000)
# This requires multiple GPUs (adjust TP_SIZE in the script based on your setup)
./scripts/host_qwen3_coder.sh

# In another terminal, start GLM-4.5 server (runs on port 30001)
./scripts/host_glm4.sh
```

**Important:**
- The model servers must be running before starting experiments
- Use `screen` or `tmux` to keep servers running in the background
- Adjust `TP_SIZE` (tensor parallel size) in the scripts based on your GPU count
- Default ports: Qwen3-Coder on 30000, GLM-4.5 on 30001

---

## 🚀 Quick Start

### 1. WebArena Experiments

Stand up the Dockerized WebArena sites first (see [docs/WEBARENA.md](docs/WEBARENA.md)), then:

```bash
# Shopping category with GPT-4.1
python -m polyskill.experiments.webarena.run_webarena \
    --config examples/configs/webarena_polyskill_gpt4.yaml \
    --category shopping \
    --model gpt-4.1
```

Available `--category` values: `shopping`, `admin`, `reddit`, `gitlab`, `map`, `cross`, `all`.

### 2. Self-Proposing Exploration

Let the agent autonomously explore and learn skills (WebArena shopping backend):

```bash
# Shopping domain (replicates Table 2 from paper)
python -m polyskill.experiments.self_proposing.run_self_proposing \
    --config examples/configs/self_proposing_shopping_gpt4.yaml \
    --domain shopping \
    --iterations 150 \
    --model gpt-4.1
```

### 3. Mind2Web Experiments (live execution + WebJudge)

Mind2Web tasks are executed on the live web and judged by the GPT-4.1 WebJudge, as in the
paper. First build (or refresh) the split files, then run a setting:

```bash
# One-time: build data/mind2web/{cross_task,cross_website,cross_domain}.json
python scripts/prepare_mind2web.py

# Cross-task split with GPT-4.1
python -m polyskill.experiments.mind2web.run_mind2web \
    --config examples/configs/mind2web_polyskill_gpt4.yaml \
    --setting cross-task \
    --model gpt-4.1
```

Available `--setting` values: `cross-task` (252 tasks), `cross-website` (177), `cross-domain` (912).
Live-web caveats (start-URL overrides, judge cost, rate limits) are covered in
[docs/MIND2WEB.md](docs/MIND2WEB.md).

### 4. Offline sanity check (no keys, no sites)

```bash
pytest -m "not llm" tests/   # full offline suite incl. a stubbed end-to-end pipeline test
```

---

## 📊 Reproducing Paper Results

### WebArena (Table 7)

```bash
# Run all models on shopping category
for model in gpt-4.1 claude-3-7-sonnet-20250219 qwen3-coder-480b-a35b glm-4.5; do
    python -m polyskill.experiments.webarena.run_webarena \
        --config examples/configs/webarena_polyskill_gpt4.yaml \
        --category shopping \
        --model $model
done
```

### Self-Proposing Exploration (Table 2, Table 8)

```bash
# Shopping domain (Table 2)
python -m polyskill.experiments.self_proposing.run_self_proposing \
    --config examples/configs/self_proposing_shopping_gpt4.yaml \
    --domain shopping \
    --iterations 150 \
    --model gpt-4.1

# Developer tools (Table 8)
python -m polyskill.experiments.self_proposing.run_self_proposing \
    --config examples/configs/self_proposing_git_gpt4.yaml \
    --domain dev_tools \
    --iterations 100 \
    --model gpt-4.1
```

### Mind2Web (Table 2, Figure 3)

Mind2Web runs in the paper's live-execution setting: tasks execute on the real web and
success is the GPT-4.1 WebJudge verdict (there is no gold reward for live tasks).

```bash
# One-time: build the task splits (cross-task / cross-website / cross-domain)
python scripts/prepare_mind2web.py

# All four models on a setting
for model_cfg in gpt4 claude qwen glm; do
    python -m polyskill.experiments.mind2web.run_mind2web \
        --config examples/configs/mind2web_polyskill_${model_cfg}.yaml \
        --setting cross-task \
        --model "$(python -c "print({'gpt4':'gpt-4.1','claude':'claude-3-7-sonnet-20250219','qwen':'qwen3-coder-480b-a35b','glm':'glm-4.5'}['${model_cfg}'])")"
done
```

The bundled splits come from the openly redistributable Multimodal-Mind2Web test release
(177 / 142 / 694 tasks — a subset of the original 252 / 177 / 912); see
[docs/MIND2WEB.md](docs/MIND2WEB.md) for details, start-URL caveats, and judge costs.

---

## 🔬 Running Baseline Methods

We include ASI and SkillWeaver as git submodules for comparison. To run the baselines:

```bash
# Initialize submodules
git clone --recursive https://github.com/simonucl/PolySkill.git
# Or if already cloned:
git submodule update --init --recursive

# Run the ASI baseline (see baselines/ASI/README.md for full setup)
cd baselines/ASI
pip install -r requirements.txt
cd asi
python run_online.py --experiment "asi" --website "shopping" --task_ids "21-25"

# Run the SkillWeaver baseline (see baselines/SkillWeaver/README.md for full setup)
cd baselines/SkillWeaver
pip install -r requirements.txt
python -m skillweaver.attempt_task __SHOPPING__ "your task description" \
    --knowledge-base-path-prefix skill_library/shopping/kb
```

Each baseline has its own environment requirements and WebArena URL configuration —
follow the submodule READMEs (`baselines/ASI/README.md`, `baselines/SkillWeaver/README.md`)
rather than the commands above verbatim. For an overview, see [baselines/README.md](baselines/README.md).

**Note:** PolySkill integrates and extends ASI components in:
- `polyskill/core/inducers/asi_inducer.py` - ASI-based skill induction with polymorphic extensions
- `polyskill/agents/agent/asi_utils/` - Adapted ASI utilities

---

## 🏗️ Architecture

### Core Components

```
polyskill/
├── core/                       # Skill induction engine
│   ├── core.py                # Orchestrator (SkillInductionCore)
│   ├── skill_storage.py       # Skill storage (PolySkillStorage)
│   ├── simple_inducer.py      # Heuristic online inducer
│   ├── online_hook.py         # Online induction hook (selects the inducer)
│   ├── inducers/              # Skill induction strategies
│   │   ├── polymorphic_inducer.py  # ★ Polymorphic abstraction (paper core)
│   │   ├── pattern_inducer.py  # Pattern-based induction
│   │   └── asi_inducer.py     # ASI-based induction (adapted)
│   └── judge/                 # LLM/VLM task-success judge (WebJudge)
├── model/                      # Unified litellm model layer (FoundationModel)
├── evaluation/                 # BrowserGym eval harness (config / loop / runner)
├── trajectory/                 # BrowserGym-native trajectory format
├── agents/                     # Agent implementations
│   ├── base.py                # Agent / BasicFMAgent base classes
│   ├── agent/                 # HSM hierarchical agent + induction wrapper
│   └── planner/               # LLM task planner
├── exploration/                # Self-proposing exploration (proposer/curriculum/loop)
├── skill_induction/            # Back-compat import shims
├── experiments/                # Entrypoints (webarena / mind2web / self_proposing)
├── prompts/                    # Prompt templates (incl. induction/polymorphic.py)
└── utils/                      # Utility functions

baselines/                      # Baseline methods (git submodules, repo root)
├── ASI/                        # Agent Skill Induction baseline
└── SkillWeaver/                # SkillWeaver baseline
```

### 🧬 Polymorphic Skill Induction — the core module (ready to use)

The paper's central mechanism — inducing an **abstract domain interface first**, then a
**site-specific concrete implementation** — is implemented and tested. Where to look:

| What | Where |
|---|---|
| Inducer (`PolymorphicInducer`) | [`polyskill/core/inducers/polymorphic_inducer.py`](polyskill/core/inducers/polymorphic_inducer.py) |
| Abstract-first induction prompt | [`polyskill/prompts/induction/polymorphic.py`](polyskill/prompts/induction/polymorphic.py) |
| Online selection (config-driven) | [`polyskill/core/online_hook.py`](polyskill/core/online_hook.py) — used when `skill_induction.use_polymorphism: true` |
| Runnable demo (no API key needed) | [`examples/demo_polymorphic_induction.py`](examples/demo_polymorphic_induction.py) |
| Unit tests | [`tests/core/test_polymorphic_inducer.py`](tests/core/test_polymorphic_inducer.py) |

Try it in ~5 seconds (offline; a canned model response is fed through the real pipeline):

```bash
python examples/demo_polymorphic_induction.py            # offline demo
python examples/demo_polymorphic_induction.py --live     # real LLM call (OPENAI_API_KEY)
```

Or from Python:

```python
from polyskill import PolymorphicInducer  # top-level export
```

### Polymorphic Skill Structure

```python
# Abstract class defines the interface
class AbstractShoppingSite:
    def search_product(self, query: str):
        """Searches for a product."""
        pass

    def add_to_cart(self, item_id: str, quantity: int):
        """Adds item to shopping cart."""
        pass

    # Compositional skill
    def find_and_purchase(self, query: str, item_id: str):
        self.search_product(query)
        self.add_to_cart(item_id)
        self.checkout()

# Concrete implementations for specific websites
class AmazonWebsite(AbstractShoppingSite):
    def search_product(self, query: str):
        # Amazon-specific implementation
        click(search_box_id)
        fill(search_box_id, query)
        keyboard_press('Enter')
```

---

## 📈 Evaluation Metrics

PolySkill introduces new metrics beyond task success rate:

1. **Skill Reusability**: Fraction of learned skills used in new tasks
2. **Task Coverage**: Percentage of tasks that benefit from skills
3. **Skill Compositionality**: How often skills build upon each other
4. **Step Reduction**: Average reduction in action steps

View metrics during evaluation:

```bash
# Results will show:
# - Task Success Rate: 63.2% (up 9.4% vs baseline)
# - Skill Reusability: 31.0% (vs 18% for ASI)
# - Task Coverage: 58% (vs 45% for baselines)
# - Avg Steps: 4.2 (vs 5.4 for baselines)
```

---

## ⚙️ Configuration

### Basic Configuration

```yaml
# examples/configs/my_experiment.yaml

skill_induction:
  enabled: true
  use_polymorphism: true          # Enable polymorphic abstraction
  abstract_class_induction: true  # Learn abstract classes
  composition_enabled: true       # Enable skill composition

  judge_method: webjudge_general
  storage_path: ./my_skills/

model_configs:
  default:
    provider: openai
    name: gpt-4.1
    temperature: 0.1

agents:
  default:
    name: hsm_v3_with_polyskill
    model_config_name: default
```

### Advanced Options

See `examples/configs/` for full configuration examples including:
- Custom skill induction strategies
- Multi-model ensemble
- Exploration strategies
- Judge customization

---

## 📝 Citation

If you use PolySkill in your research, please cite:

```bibtex
@article{yu2025polyskill,
  title={PolySkill: Learning Generalizable Skills Through Polymorphic Abstraction},
  author={Yu, Simon and Li, Gang and Shi, Weiyan and Qi, Peng},
  journal={arXiv preprint arXiv:2510.15863},
  year={2025}
}
```

---

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

### Development Setup

```bash
# Install dev dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/

# Format code
black polyskill/
flake8 polyskill/
```

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

We acknowledge **[Orby](https://www.orby.ai/)** (now part of Uniphore) for providing the computational resources and infrastructure support that made the experiments in this paper possible. We thank the authors of **[ASI (Agent Skill Induction)](https://github.com/zorazrw/agent-skill-induction)** and **[SkillWeaver](https://github.com/OSU-NLP-Group/SkillWeaver)** for their pioneering work on skill induction in web agents, which inspired and informed this research. We are grateful to **[SGLang](https://github.com/sgl-project/sglang)** for their exceptional day-0 support and rapid resolution of issues when hosting Qwen3-Coder and GLM-4.5 models. This work builds on **[BrowserGym](https://github.com/ServiceNow/BrowserGym)** for web agent evaluation, and leverages the **[Mind2Web](https://osu-nlp-group.github.io/Mind2Web/)** and **[WebArena](https://webarena.dev/)** benchmarks for rigorous evaluation.

---

## 📧 Contact

For questions or issues:
- **Simon Yu**: yu.chi@northeastern.edu
- **GitHub Issues**: https://github.com/simonucl/PolySkill/issues

---

## 🔗 Links

- 📄 **Paper**: https://arxiv.org/abs/2510.15863
- 💻 **Code**: https://github.com/simonucl/PolySkill
- 📊 **Mind2Web**: https://osu-nlp-group.github.io/Mind2Web/
- 🌐 **WebArena**: https://webarena.dev/

---

**Made with care by the PolySkill Team**

[Back to Top](#polyskill-learning-generalizable-skills-through-polymorphic-abstraction)
