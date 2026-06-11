# Development workflow

## Before editing

- Restate the requested behavior.
- Read the project context and relevant source files.
- Check the existing CLI and tests.
- For a multi-file change, propose a short plan and wait for validation.

## During the change

- Work in small steps.
- Preserve current commands unless the request explicitly changes them.
- Keep generated files out of Git unless they are workshop examples.
- Add a focused test for new logic or a fixed bug.

## Before finishing

```bash
python -m pytest -q
```

Then run the exact command affected by the change. Review `git diff` and report:

- files changed;
- behavior added or corrected;
- tests and manual checks performed;
- known limitations.

