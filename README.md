<img width="30" height="30" alt="TopoptComec_logo" src="https://raw.githubusercontent.com/ninja7v/topoptcomec/main/topoptcomec/icons/window_icon.png" /> TopoptComec
============
**Interactive topology optimization for compliant mechanisms — unleash your creativity!**

<img width="900" alt="TopoptComec_demo" src="https://raw.githubusercontent.com/ninja7v/topoptcomec/main/docs/images/demo.gif" />

## What is TopoptComec?
TopoptComec helps you design compliant mechanisms — flexible structures that achieve motion through material deformation rather than joints.

Simply draw your domain, set forces and supports, choose your material and optimizer, then watch the algorithm sculpt the optimal shape — in 2D or 3D.

## Why using TopoptComec?
None of the existing competing solutions combine all of these features in a single tool:
- 🔨 **Rigid structure *and* compliant mechanism**  — Same solver, just change the loads.
- 🧊 **2D *and* 3D support** — Real engineering isn’t flat.
- 🌀 **Linear *and* non-linear analysis** — Optimize for small or large displacements.
- 🚀 **Fast, like really fast** — Designed for performance, not academic demos.
- 🧪 **Flexible** — Tons of parameters to tweak → infinite design possibilities.
- 🔍 **Built-in analysis** — Check printability, measure displacements and see where stress concentrates.
- 🍰 **Easy to use** — Intuitive GUI *and* CLI, piece of cake to use.
- 🔓 **Open source** — Transparent, extensible. No black boxes.

## 🚀Quick Start
### 1. Install
Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if you don't already have it, then run:
```bash
uv tool install topoptcomec
```
or, with Python 3.12 or newer, `pip install topoptcomec`.

### 2. Run
Results are saved in a `results` folder inside the folder you run it from.
#### GUI:
```bash
topoptcomec
```
#### CLI:
```bash
topoptcomec -p ForceInverter_2D --preview
```

<img width="600" alt="TopoptComec_cli" src="https://raw.githubusercontent.com/ninja7v/topoptcomec/main/docs/images/cli.png" />

#### Faster solver (optional, x86-64 only):
```bash
uv tool install "topoptcomec[fast]"
```
Installs [pypardiso](https://github.com/haasad/PyPardisoProject) (Intel MKL PARDISO), which is used automatically: several times faster in 2D, tens of times faster in 3D.

#### From source:
```bash
git clone https://github.com/ninja7v/topoptcomec.git
cd topoptcomec
uv run topoptcomec
```
In a clone, put `uv run` before every `topoptcomec` command, and use `uv sync --extra fast` for the faster solver.

### 3. Create
Tweak the parameters or choose a preset and hit "Create"!

### Update
Check for a new release from the terminal:
```bash
topoptcomec update --check
```
or click the update button in the GUI header. Then upgrade with the tool you
installed it with: `uv tool upgrade topoptcomec` or
`pip install --upgrade topoptcomec`. Git clones update themselves with
`uv run topoptcomec update` when they have no uncommitted changes. See
[docs/UPDATING.md](https://github.com/ninja7v/topoptcomec/blob/main/docs/UPDATING.md) for supported installation methods,
exit codes, and manual update steps.

> **Units:** TopoptComec is unit-agnostic — one grid element = one length unit, and `E`/forces are whatever consistent unit system you choose. See [docs/GLOSSARY.md](https://github.com/ninja7v/topoptcomec/blob/main/docs/GLOSSARY.md) (Units and Conventions) for details, including the artificial-spring convention at load points.

> **Presets:** the CLI and GUI combine the built-in presets, your saved presets (`~/.topoptcomec/presets.json`) and a `presets.json` in the current directory; on a name clash the later one wins. The GUI saves only your own presets, to `~/.topoptcomec/presets.json`, so the checkout stays clean for the updater (CLI: `--presets FILE` uses that file only).

### Export
Once you’re happy with your mechanism, export it for visualization in ParaView or for refinement in your favorite CAD software.

Select a preset and check "Save frames" (CLI: `-d -i`) to also get animated GIFs of your mechanism taking shape and moving.

## 📖Wiki
The interface should feel intuitive, but you’ll find detailed visual explanations in the [Wiki](https://github.com/ninja7v/TopoptComec/wiki).

<img width="700" alt="BeeSting_3D" src="https://raw.githubusercontent.com/ninja7v/topoptcomec/main/docs/images/BeeSting_3D.png" />

## ✍️Contribute
Ideas, bug reports, or pull requests — all are welcome. Let’s build something awesome together!

See the [CONTRIBUTING.md](https://github.com/ninja7v/topoptcomec/blob/main/CONTRIBUTING.md) file for details.

Thank you for using TopoptComec 🙂

> Just optimize!

## Licensing
This project is licensed under the MIT License - see the [LICENSE.txt](https://github.com/ninja7v/topoptcomec/blob/main/LICENSE.txt) file for details.

This project also uses the PySide6 library, which is licensed under the GNU Lesser General Public License v3.0 (LGPLv3). The source code for PySide6 can be obtained from its official repository: [https://github.com/pyside/pyside-setup](https://github.com/pyside/pyside-setup).
