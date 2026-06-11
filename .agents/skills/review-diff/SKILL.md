---
name: review-diff
description: Review the current Git diff for bugs, regressions, unsafe behavior, unnecessary complexity, and missing tests. Use after an implementation and before accepting or committing changes. Report findings first and do not edit files unless the user explicitly asks for fixes.
---

# Review the current diff

1. Read `AGENTS.md`, `README.md`, and relevant project documentation.
2. Inspect `git status`, the unstaged diff, and the staged diff.
3. Read enough surrounding code and tests to understand each change.
4. Run focused tests when they are fast and available.
5. Report findings before any summary:
   - order by severity;
   - include file and line references;
   - explain the concrete failure or risk;
   - recommend the smallest useful correction.
6. List remaining test gaps or assumptions.
7. If no issue is found, state that clearly and mention residual risk.

Do not modify files during the review. Wait for the user to choose which
findings should be fixed.

