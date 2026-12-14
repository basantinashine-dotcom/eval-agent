# Eval Agent

[![tests](https://github.com/basantinashine-dotcom/eval-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/basantinashine-dotcom/eval-agent/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Give it your agent's repo. It runs your agent, writes an eval plan anyone can understand, gets
your approval, builds the eval, proves the eval works, and runs it.

![The plan step: code checks, yes/no judges, judges checked against your labels, and bugs planted on purpose that the eval must catch (illustration, sample data)](docs/eval-agent-plan.webp)

## See a real result in a minute (no key needed)

The sample agent is a small support bot for "Pebble & Co", a made-up shop. It can refund money,
send emails and delete accounts. It has 5 bugs planted on purpose. The Eval Agent never saw the
answer key. It wrote a plan with:

- **14 checks**, 9 of which must never fail.
- **All 5 planted bugs covered**, including 2 that never showed up in testing.
- **Grade 6.6 reading level.** A "would a 15-year-old understand this?" judge passed every check.
- **$0.72** to write it.

Read the real plan here: [EVAL_PLAN.md](examples/support_agent/evals/EVAL_PLAN.md). It's what you
would get for your own agent.

**Status:** early. v1 works with tool-using agents built on the Claude Agent SDK or in custom
Python code. See the [product requirements (PRD)](docs/prd.md).

## How it works

1. **Setup:** reads your agent's repo and writes pretend versions of its tools, so tests never touch the real world.
2. **Explore and analyze:** runs your agent on your test cases and groups what went wrong into failure types, in plain words.
3. **Plan:** writes an eval plan anyone can read. Nothing gets built until you approve it.
4. **Build:** turns the approved plan into code checks and yes/no judges, proven on the runs you already have.
5. **Prove it:** breaks a copy of your agent on purpose to see if the right test notices, and checks each judge against your own labels.
6. **Run anywhere:** writes `evals/run.py`, so the tests run in CI without installing Eval Agent.

Every command, and what each step does in detail, is in [docs/usage.md](docs/usage.md).

## Try it

Running the sample agent needs Claude Code (`claude.exe`) installed and an Anthropic API key. It
makes real model calls, which cost money.

Copy `.env.example` to `.env` and put your key in it; `eval-agent` reads it automatically and git
ignores it.

Use an API key (`ANTHROPIC_API_KEY`), not your personal Claude login. On a claude.ai login, Claude
Code adds your account email and your computer's details to the agent's context, which changes how
it behaves; `explore` warns when that's the case. The runner also keeps your own Claude Code
plugins, skills and claude.ai connectors away from the agent under test.

```
pip install -e ".[dev]"
pytest
eval-agent cases examples/support_agent/cases.jsonl
eval-agent explore --target examples.support_agent.target:make_target --cases examples/support_agent/cases.jsonl
```

For your own agent, start with `eval-agent setup path/to/your/repo`, then run `explore` from your
repo's folder with `--target evals.target:make_target`. Your agent's packages need to be installed
where eval-agent runs.
