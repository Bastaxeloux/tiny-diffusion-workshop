# Workshop prompts

## 1. Analyse and document the project

```text
Explore this repository before changing anything.

Explain:
- what the project does;
- the main data flow;
- the commands used to install, train, and generate an image;
- the role of each important file;
- any missing documentation or obvious risk.

Then propose a concise documentation structure for the repository.
Do not modify files until I approve the proposal.
```

## 2. Add persistent context

```text
Create concise project context for future coding agents.

Add:
- an AGENTS.md for Codex;
- a CLAUDE.md for Claude Code;
- docs/project_context.md;
- docs/workflow.md.

Keep the files short. Preserve all existing commands. Require a plan before
non-trivial changes, focused tests when logic changes, and a final diff summary.
Do not add dependencies.
```

## 3. Plan reverse-diffusion GIF support

```text
Work in plan mode. Inspect the sampling path and tests before proposing changes.

I want `python -m tiny_diffusion.sample --checkpoint checkpoints/dino.pt
--make-gif` to keep producing the final PNG and also create an animated GIF.

The GIF must show successive states of one sample during reverse diffusion,
from Gaussian noise to the generated point cloud. It must not show training
epochs.

Constraints:
- preserve the current static command;
- keep the implementation CPU-friendly;
- modify at most four source/config/test files unless justified;
- add focused tests;
- explain any new dependency.

Return the files to change, implementation steps, tests, and risks. Do not code
until I approve the plan.
```

## 4. Implement the approved GIF plan

```text
Implement the approved plan.

Run the focused tests and the real sampling command. At the end, report:
- files changed;
- commands executed;
- generated PNG and GIF paths;
- remaining limitations.
```

## 5. Review the result

```text
Review the current Git diff without modifying files.

Look for bugs, regressions, incorrect reverse-diffusion logic, excessive
complexity, fragile error handling, and missing tests. Report findings first,
ordered by severity, with file and line references. If you find no issue, say
so clearly and list the remaining test gaps.
```

## 6. Train from an image

```text
Inspect the existing image-to-points workflow and documentation.

Use the provided PNG to:
1. convert the dark pixels into a normalized 2D point cloud;
2. save a preview;
3. train a short CPU model;
4. generate a final PNG;
5. generate a reverse-diffusion GIF if the feature is available.

Use the documented commands where possible. Do not change the implementation
unless a command fails, and explain any required correction before editing.
```

