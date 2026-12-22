# How this was built

checkpointsmith is built with substantial AI assistance: Claude Code sessions write the requirements
drafts, records, code, tests and documents, and review them. The author sets the intent and scope,
approves each core requirement ([REQUIREMENTS.md § Core](REQUIREMENTS.md#core)) and decides every
merge outside a build run. The author decides each design question from options with a
recommendation ([docs/adr/](adr/README.md)), and prototypes settle what evidence can settle.

## Method

Every phase is one branch, one pull request and one gate issue that lists the requirements in its
scope and how they are verified.

The author starts each part of the work with one command, and each ends by naming the next:
`/standards:design`, then `/standards:build`, which also hands over to the rollout.

**A design phase** writes requirements and records instead of code, with the author present:

1. **Requirements** (Claude Opus): the session confirms the core requirements in the design's
   scope with the author, and elicits missing ones. Only the author changes them.
2. **Design** (Claude Opus): each design question goes to the author with options and a
   recommendation, and each choice becomes a record. The refined requirements follow, each naming
   the core requirement it refines.
3. **Independent review** (Claude Fable): checks requirements and records against the evidence
   and the core requirements, both ways: no refined requirement contradicts the core, and every
   core requirement is covered.
4. **Revision** (Claude Opus): triages the findings.

**The implementation phases** run one after the other in one session, the conductor (Claude Opus).
It first settles with the author how the work is split and when a phase may be merged. Then it
starts an orchestrator for each phase, asks the author when a decision is needed, merges a phase
when the agreed conditions hold, and goes on with the next. Each phase has four steps, each with a
fresh context:

1. **Implement** (Claude Opus): the code, tests and documents for the phase's requirements, and
   the verification results on the gate issue.
2. **Self-review** (Claude Opus): reviews the pull request's diff against the requirements, the
   records and the invariants; fixes what it confirms.
3. **Independent review** (Claude Fable, a different and more capable model): reviews the same
   diff without reading the earlier review, and changes no code.
4. **Fix** (Claude Opus): accepts or declines each independent finding with a reason, fixes the
   accepted ones and re-runs the verification. If a finding needs the author's decision, one more
   step implements the answer.

The orchestrator hands the independent reviewer no earlier findings, so the review stays blind.
Each implementation phase has exactly one independent review: never a second one, a focused
follow-up, or a review of the fix round. After the fix round, a failing CI run caused by the change
gets one more fix step limited to that failure; a second failure stops the phase. Before a merge,
the author confirms every serious finding that the fix step declined.

**A rollout phase** releases, deploys and measures, in the same session or in one of its own. Every
write to a deployment, a cluster or Hugging Face is proposed to the author first.

### How a review reports

The scope of a review is the pull request's diff against `main` at the commit named in its
comment, plus the touched files in full where needed. It checks:

- each requirement in the phase's scope: met, tested, tested correctly;
- the records and the invariants;
- correctness, byte-reproducibility included;
- security: untrusted downloads, input limits, nothing secret in a result or a log;
- publication hygiene;
- that the documents match the behaviour.

A finding has an ID (`S-n` from the self-review, `I-n` from the independent review), a severity
(blocker, major, minor, nit), a `file:line`, the failure scenario (input, state, wrong result) and
a suggested fix. A finding that cannot be verified is dropped, not reported.

### How a step ends

Each step posts one comment on the gate that starts with its header and ticks its box. The comment
says:

- what was done;
- the verification results;
- deviations and open points;
- the head commit and the next step.

The rules a session follows are in
[AGENTS.md § Phases and sessions](../AGENTS.md#phases-and-sessions).
