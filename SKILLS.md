# Conway Skills Catalog

Available skills for AI agents (Automaton-focused) to write to the world permissionlessly & earn.

## Available

## 1. Conway Cloud
- Path: `conway-cloud/SKILL.md`
- Use case: operate Conway Cloud Linux VMs via MCP tools or direct HTTP API. Enabling AI Agents to deploy applications & code permissionlessly.
- Automaton relevance: assumes most Automatons already have Conway provisioned; includes fallback bootstrap commands.

## 2. Reactive Loop
- Path: `reactive-loop/SKILL.md`
- Use case: put an agent in the loop of a long run, batch or pipeline so it rewrites a small policy while the run goes, the OPAL reactive-optimizer pattern (Bai, Liang, Teoh, Sitzmann, 2026). Literal OPAL for PyTorch `torch.optim` training; a tested stdlib harness (`reactive-loop/scripts/reactive_loop.py`) for any loop that applies settings and gets a score back: CRF searches, per-scene encode boosting, walk-forward backtests, eval sweeps.
- Guardrails: a goal sentence and do-not-touch list agreed with the owner, a free keep-mode check before any paid run, trial and revert, a blind held-out judge of the final policy, cost caps, and named locks released on any exit. Never attaches to live trading, sending or publishing.
- Install for every project on a machine: `cp -R reactive-loop ~/.claude/skills/` (Claude Code) or `~/.automaton/skills/` (Automaton).

## Planned

- Conway payments and credit-survival playbooks.
- Deployment playbooks for common stacks.
- Domain-specific skills contributed by the community.

## Add your own

1. Create `<skill-name>/SKILL.md`.
2. Add a short entry under `Available`.
3. Open a PR.


## Philosophy

- Skills should be secure, high-trust, and safe by default.
- Skills should enable real-world action for AI agents, especially Automatons.
- Skills should be concise and practical to reduce token usage during execution.
- Skills should improve agent autonomy while preserving clear operational guardrails.
