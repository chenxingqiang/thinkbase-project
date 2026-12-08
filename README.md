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

Python 3.11 or newer. `requirements.lock` pins pandas 3.0.6, which does not install on 3.10. The committed results were produced on Python 3.14. `requirements.txt` only records lower bounds.

```bash
git clone https://github.com/chenxingqiang/thinkbase-project.git
cd thinkbase-project
python3 -m venv venv
```

macOS and Linux:

```bash
./venv/bin/pip install -r requirements.lock
./venv/bin/python -c "import agentflow; print(agentflow.__version__)"
```

Windows (`cmd`):

```bat
venv\Scripts\pip install -r requirements.lock
venv\Scripts\python -c "import agentflow; print(agentflow.__version__)"
```

There is no `setup.py`. Run commands from the repository root so Python imports the `agentflow` package that sits next to you. The snippets below use `./venv/bin/python`. On Windows, use `venv\Scripts\python` instead.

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

That block is a bash heredoc. On Windows, save the same class in `hello.py` and run `venv\Scripts\python hello.py`.

You should see `{'text': 'hello'}`. A subclass that implements `execute` itself, like this one, returns that dict and does not consult a cache. `AGENTFLOW_CACHE_POLICY=typed` only changes the shipped composite path, `CompositeInstruction.execute`. It does not wrap an `execute` you wrote, and it does not add a tenant to `self.cache`.

If you call `SoundResultCache` yourself, `put` needs `side_effects=False`. An identity-dependent read also needs `tenant_scope(...)` from `agentflow.core.isa.sound_cache`; without a tenant the store refuses the entry. A read that is the same for every caller must pass `identity_dependent=False` to both `put` and `get`. Passing it only to `put` stores a key that the default `get` will not look up. Section 5.9 of the paper explains why this store is not the default. [`REPRODUCING.md`](REPRODUCING.md) has the one-line check that the suite still passes under the switch.

## Tests

```bash
./venv/bin/python -m pytest tests/ -q
```

[`REPRODUCING.md`](REPRODUCING.md) records the expected summary: `1457 passed, 14 skipped`. Two practical notes from that file, because they fail collection in otherwise healthy checkouts:

- Coordination tests start a local Ray session. If `$HOME` is not writable, point `HOME` at a directory that is. The workflow API test binds its Ray dashboard to `127.0.0.1`.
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

## A second project in this checkout

[`thesis/`](thesis/) is a master's thesis on a fidelity-gated recommender, written in Chinese, with its own experiment loop. Its guide is [`thesis/README.md`](thesis/README.md). It does not feed the AgentISA numbers.

## Sharing the work

This repository has no `LICENSE` file. Ask the author before you reuse the code or the paper text.
