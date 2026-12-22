## Summary

<!-- What changes and why. The title is a Conventional Commit: fix: …, feat: …, docs: … -->

## User-facing changes

<!-- A command, argument or output of the CLI, the recipe format, the image's entry point, user or
volumes. Write "None" if there are none. -->

## Checklist

- [ ] `uv run ruff check . && uv run ruff format --check . && uv run pytest && uv run python scripts/publication_screen.py` passes.
- [ ] Documents named in the triggers (CONTRIBUTING.md § Documentation) are updated; changed facts
      are updated at their home, and mentions elsewhere still only link.
- [ ] Every touched statement is re-verified against the code, and relative links resolve.
- [ ] The diff and the commit messages contain no environment details (hosts, cluster names,
      domains, IPs, paths, usage figures, tuned values outside `recipes/serving/`).
