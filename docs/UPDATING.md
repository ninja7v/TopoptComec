# Updating TopoptComec

TopoptComec checks the official GitHub releases page:
<https://github.com/ninja7v/TopoptComec/releases>. Only stable releases are
offered; prereleases are ignored.

## Check for updates

```bash
topoptcomec update --check
```

This prints the installed version, the latest stable version, and the release
notes. It does not download or install anything.

## Update from the terminal

```bash
topoptcomec update
```

The command shows the new version and release notes, then asks for
confirmation. To install without a prompt (for scripts):

```bash
topoptcomec update --yes
```

Exit codes:

| Code | Meaning |
| ---- | ------- |
| `0` | Up to date, update installed, check-only run, or update cancelled |
| `1` | Network, release metadata, or installation error |
| `2` | Confirmation was required but the session is not interactive (`--yes` missing) |
| `3` | An update exists but must be installed manually |

`topoptcomec --version` prints the installed version.

## Update from the GUI

Click the update button at the top-left of the header (it replaces the former
info button). Clicking the **TopoptComec** title opens the project's GitHub page.

- If you already run the latest version, a short message says so.
- If an update is available, a Yes/No question asks whether to update.
- Progress is shown in the status bar; success asks you to restart TopoptComec.

The window stays responsive while the check or update runs. Only one update
check or installation can run at a time.

## Which installations can update automatically?

| Installation | Automatic update |
| ------------ | ---------------- |
| Git clone (the documented `git clone` + `uv run topoptcomec` workflow) | Yes, local `results/` changes do not block it |
| Standalone PyInstaller executable | No; the app links to the release page |
| Package installed from PyPI (`uv tool`, `pipx`, or `pip`) | No; the app prints the matching upgrade command |

### Git checkout

The updater fetches tags from `origin` and fast-forwards the current branch to
the release tag with `git merge --ff-only`. It refuses to do anything when:

- there are uncommitted or untracked changes outside `results/`,
- local commits make a fast-forward impossible,
- the release tag is missing or does not match the release version.

Nothing is overwritten in those cases. Commit or stash your work, then run the
update again. Because the previous revision remains in the git history, you
can return to it with `git reset --hard ORIG_HEAD` if needed (this discards any
changes made after the update).

Results are tracked so regenerated outputs show up in diffs. Local changes
under `results/` never block an update: tracked result changes are discarded,
while untracked result directories (your custom presets) are stashed and
restored. If the release adds a preset with the same name, the release version
wins and your copy stays in the stash; apply it later with `git stash pop`. The
GUI saves your presets to `~/.topoptcomec/presets.json` instead of the
repository, so presets of a new release show up alongside your own ones.

To update a checkout manually:

```bash
git fetch --tags origin
git checkout v4.0
uv sync
```

### Installed package

The updater does not replace files inside `site-packages`: they belong to the
tool that installed them, and may be in use. Quit TopoptComec and run the
command matching your installation:

```bash
uv tool upgrade topoptcomec
pipx upgrade topoptcomec
pip install --upgrade topoptcomec
```

The CLI and GUI print the right one when an update is available. A release
reaches PyPI a few minutes after it appears on GitHub.

### Standalone executable

No platform binaries are published yet, so the updater does not replace a
running executable. The CLI and GUI explain how to update manually:

1. Open the release page printed by the update command/dialog.
2. Download the release.
3. Quit TopoptComec, replace the old executable, and start the new version.

## Safety and failures

- Downloads require HTTPS and trusted GitHub hosts, are written to a temporary
  `.part` file, and are moved into place only after the SHA-256 digest
  published with the release matches. Artifacts without a published digest are
  not treated as verified.
- A checksum mismatch or interrupted download discards the partial file and
  leaves the existing installation untouched.
- A digest published alongside the release detects corruption. It is not a
  cryptographic signature: the updater does not claim that a release is
  authenticated.
- The CLI prints recovery instructions after a failed installation. The GUI
  keeps working and lets you retry or open the release page.
- Update checks are only performed when you run `topoptcomec update` or open
  the GUI update dialog. Application startup never requires the network.

## Release checklist for maintainers

The version has a single source: `topoptcomec/version.py`. `pyproject.toml`
reads it dynamically.

Between releases, `main` carries the next version with a `.devN` suffix (e.g.
`5.0.dev0` after `v4.0`): it sorts after the last release and before the next
one, so git installs of `main` are reported as ahead of the latest release and
are still offered the next release once it is published. Hotfixes of a
released version are made on a branch from its tag (e.g. `4.x` from `v4.0`).

1. Bump `__version__` in `topoptcomec/version.py`, dropping the `.devN`
   suffix (e.g. `5.0.dev0` becomes `5.0`).
2. Merge to `main`, then create and push a matching tag, e.g. `v3.1`
   (a leading `v` is optional when comparing versions).
3. Publish a GitHub release for that tag with the release notes. Do not mark
   stable releases as prereleases.
4. Check that the `Release` workflow (`.github/workflows/release.yml`)
   succeeded: it verifies that the tag matches `__version__`, tests the built
   wheel, and uploads it to PyPI. If it fails before the upload, delete the
   release and its tag, fix the problem, and start again from step 2.
   Once uploaded, a version can never be uploaded again: fix it with a new
   version.
5. Bump `__version__` on `main` to the next `.dev0` version.

To test the build without publishing, run the `Release` workflow manually from
the Actions tab.

The updater uses GitHub's `/releases/latest` endpoint, which already excludes
prereleases. Publishing optional downloadable binaries would allow future
automatic installation for standalone builds; the current updater deliberately
does not invent one.

### One-time PyPI setup

On <https://pypi.org/manage/account/publishing/>, add a pending GitHub
publisher with:

| Field | Value |
| ----- | ----- |
| PyPI project name | `topoptcomec` |
| Owner | `ninja7v` |
| Repository name | `topoptcomec` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

The first upload creates the project; until then the name is not reserved.
Optionally, require a manual approval for the `pypi` environment in the
repository settings (Settings > Environments).
