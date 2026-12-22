---
name: Gate
about: "One phase of the workflow standard: its scope, verification and step checklist"
title: "Phase <n>: <goal>"
labels:
  - gate
---

Pull request: <link, added by the first step that opens it>

## Goal

<One or two sentences: the problem and what success looks like.>

## Scope

- Requirements: <the core requirements in scope (C-n) and, with a user interface, the user tasks
  (T-n); for an implementation phase, the refined ones (R-n) and the tasks it completes>
- Records: <decision or ADR numbers this phase follows or writes>
- Out of scope: <what this phase does not touch>

## Tasks

- <task>

## Verification

- <command or measurement, and what it must show>

## Done when

- <observable condition>

## Steps

Keep the list for this phase's type and delete the others.

Design:

- [ ] Requirements (author's approval recorded)
- [ ] Experience (author's sign-off recorded; only with a user interface)
- [ ] Design
- [ ] Independent review
- [ ] Revision

Implementation:

- [ ] Implement
- [ ] Self-review
- [ ] Independent review
- [ ] Fix

Rollout:

- [ ] Release
- [ ] Exposure review
- [ ] Deploy
- [ ] Measure
