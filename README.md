# AgentISA

Agent behavior, written down so a compiler can see it.

This repository is the code, the measurements, and the paper for **AgentISA: Formal Instruction Set Design for LLM Agents**. An agent program is a stream of instructions with contracts. A small compiler can fuse, drop, and cache that stream, and a typed result cache refuses a hit it cannot justify. The numbers in the paper — including the zeros — are produced from this tree.

You do not need an API key to read the paper, run the tests, or check the offline numbers.

## Pick a door

| You want to… | Start here |
| --- | --- |
| Read the argument | [`docs/AgentISA.md`](docs/AgentISA.md) or the PDF [`docs/AgentISA.pdf`](docs/AgentISA.pdf) |
| See every number's command | [`REPRODUCING.md`](REPRODUCING.md) |
| Run the code in five minutes | [Install](#install), then [Say hello](#say-hello) |
| Check that your machine agrees with the paper | [Tests](#tests) and [Check the numbers](#check-the-numbers) |
| Find where a mechanism lives | [Map](#map) |

The supplementary material is [`docs/AgentISA_supplementary.md`](docs/AgentISA_supplementary.md). Proofs, protocols, and the long tables live there.

## Install

Python 3.10 or newer. The committed results were produced on Python 3.14; `requirements.lock` is the exact set of packages behind those results. `requirements.txt` only records lower bounds.

```bash
git clone https://github.com/chenxingqiang/thinkbase-project.git
cd thinkbase-project
python3 -m venv venv
./venv/bin/pip install -r requirements.lock
```

There is no `setup.py`. Run commands from the repository root so Python imports the `agentflow` package that sits next to you.

```bash
./venv/bin/python -c "import agentflow; print(agentflow.__version__)"
```

That should print `0.1.2`.

Live examples (a real model, Exa, Supabase) read keys from the environment. Copy [`.env.example`](.env.example) to `.env` only when you are running one of those. The test suite and the offline paper checks do not look at it.

## Say hello

An instruction is a small class: an identity, a declaration of whether it has side effects, and an `execute` method. This one returns the text you hand it.

```bash
./venv/bin/python - <<'PY'
import asyncio
from agentflow.core.isa.instruction import Instruction, InstructionType

class Echo(Instruction):
    def __init__(self):
        super().__init__(
            id="echo",
            name="echo",
            type=InstructionType.CONTROL_FLOW,
            params={},
            side_effects=False,
            description="Return the text it was given",
        )

    async def execute(self, input_params):
        return {"text": input_params["text"]}

async def main():
    print(await Echo().execute({"text": "hello"}))

asyncio.run(main())
PY
```

You should see `{'text': 'hello'}`.

The result cache on that path is the legacy store. A typed cache that keeps the tenant in the key and drops entries a write can touch is opt-in: set `AGENTFLOW_CACHE_POLICY=typed` for instructions that declare `side_effects=False`. The paper's Section 5.9 explains why that is not the default. [`REPRODUCING.md`](REPRODUCING.md) has the one-line check that the suite still passes under the switch.

## Tests

```bash
./venv/bin/python -m pytest tests/ -q
```

[`REPRODUCING.md`](REPRODUCING.md) records the expected summary: `1457 passed, 14 skipped`. Two practical notes from that file, because they fail collection in otherwise healthy checkouts:

- Coordination tests start a local Ray session. If `$HOME` is not writable, point `HOME` at a directory that is, or set `RAY_AUTH_MODE=disabled`.
- A SOCKS proxy in `all_proxy` makes `litellm` fail at import when `socksio` is absent. Unset `all_proxy` and `ALL_PROXY` before collecting.

A smaller slice, the coordination and security tests the paper counts as 43:

```bash
./venv/bin/python -m pytest \
  tests/core/isa/test_coordination.py \
  tests/core/instructions/test_agent_coordination.py -q
```

## Check the numbers

Every cited figure in the paper is recomputed from a committed JSON by:

```bash
./venv/bin/python scripts/number_regression.py
```

Use the venv interpreter. The script re-collects the suite with `sys.executable`, and an interpreter that cannot import the project reports a count mismatch rather than a drifted number.

Regenerating a single experiment, rebuilding the PDF, and the live-gateway runs are tabulated in [`REPRODUCING.md`](REPRODUCING.md). The PDF build is `./venv/bin/python scripts/build_paper.py`, which needs pandoc and a XeLaTeX install with the ACM `acmart` class.

## Map

| Path | What it is |
| --- | --- |
| [`agentflow/`](agentflow/) | The library. The instruction set, cache, compiler, and coordination code are under [`agentflow/core/isa/`](agentflow/core/isa/). |
| [`tests/`](tests/) | The pytest suite: `unit`, `core`, `system`, `instructions`, `performance`. |
| [`examples/benchmarks/`](examples/benchmarks/) | The paper's experiment scripts and the JSON they must match. |
| [`examples/real_traces/`](examples/real_traces/) | Recorded trajectories the replay experiments read. |
| [`docs/`](docs/) | The paper, the supplement, figures, and older tutorials. |
| [`scripts/`](scripts/) | Paper build and the number-regression gate. |
| [`config/`](config/) | Sample agent and workflow configuration. |
| [`thesis/`](thesis/) | A separate master's thesis. See below. |

`docs/tutorials/` is an older walkthrough of the instruction API. When a tutorial and the paper disagree, follow the paper and the tests.

`supabase/template_sources/` is a pile of LaTeX templates. It is not part of the runtime.

## A second project in this checkout

[`thesis/`](thesis/) is a master's thesis on a fidelity-gated recommender, written in Chinese, with its own experiment loop. Its guide is [`thesis/README.md`](thesis/README.md). It does not feed the AgentISA numbers.

## Sharing the work

This repository has no `LICENSE` file. Ask the author before you reuse the code or the paper text.
