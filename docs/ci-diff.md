# Architecture diffs on pull requests

`archlens ci-diff` compares the model at two git refs and writes a Markdown report that fits a PR
comment:

- **Totals:** parameters, estimated training memory, FLOPs (with `--tier 2`), module and lint
  counts, as base / head / change.
- **Modules:** added, removed or replaced modules, and changed repeat counts (e.g. `blocks.0` ×4 → ×6).
- **Hyperparameters:** changed values, with the file and line each new value comes from. One
  edit to a shared config value is reported once, with the number of layers that use it.
- **Lint findings:** new and resolved. A finding that only moved a few lines is not counted as new.

```bash
archlens ci-diff main..HEAD                      # Markdown to stdout
archlens ci-diff origin/main...HEAD --repo models/vit --out comment.md --svg diff.svg
archlens ci-diff HEAD~1..HEAD --format json      # machine-readable
archlens ci-diff main..HEAD --fail-on new-errors # non-zero exit if the PR adds lint errors
```

Both refs are extracted with `git archive` into temporary folders, so your checkout is never
modified.

- **Safe by default.** The default `--tier 1` is static analysis, so no code from the PR is
  executed, and it is safe to run on untrusted pull requests.
- **Exact numbers.** `--tier 2` builds the model on the meta device for exact parameter counts
  and FLOPs. It needs a Python with torch and imports (runs) the PR's model code.

`--svg diff.svg` writes a thumbnail of the head architecture with **added** blocks outlined in
green and **changed** blocks in amber. Upload it somewhere and pass `--svg-url` to embed it in the
Markdown.

## GitHub Actions

```yaml
name: ArchLens
on:
  pull_request:
permissions:
  contents: read
  pull-requests: write
jobs:
  diff:
    if: github.event.pull_request.head.repo.full_name == github.repository  # fork tokens are read-only
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with: { fetch-depth: 0 }
      - uses: astral-sh/setup-uv@v6
      - run: uvx archlens ci-diff "origin/${{ github.base_ref }}...HEAD" --out comment.md
      - env: { GH_TOKEN: "${{ github.token }}", PR: "${{ github.event.pull_request.number }}" }
        run: gh pr comment "$PR" --body-file comment.md --edit-last || gh pr comment "$PR" --body-file comment.md
```

The report starts with a hidden `<!-- archlens-ci-diff -->` marker, so other bots can find and
update their earlier comment instead of adding a new one.
