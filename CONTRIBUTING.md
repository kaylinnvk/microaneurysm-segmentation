# Contributing Guide

Welcome to the Microaneurysm Segmentation project!

This guide explains how to work on the project, organize your files, and upload your changes to GitHub.

**You don't need to be familiar with Git or neural network training to get started.** Just follow the steps below.

---

## 1. Who works on what?

Each member is mainly responsible for one part of the project.

| Member | Responsibility | Main files/folders |
|---|---|---|
| A | Data preparation & integration | `src/data_processing/`, `src/pipeline.py` |
| B | Coarse U-Net | `src/models/coarse_unet.py`, `src/training/train_coarse.py` |
| C | Patch U-Net | `src/models/patch_unet.py`, `src/training/train_patch.py` |
| D | MLP selector & baseline strategies | `src/models/selector.py`, `src/selection/`, `src/training/train_selector.py` |
| Everyone | Testing, evaluation & documentation | `tests/`, `docs/`, `results/` |

**Rules:**
- Work primarily in your assigned files.
- If you need to change someone else's code, discuss it with them first.
- Before changing shared files such as `pipeline.py`, `configs/`, or `pyproject.toml`, let the team know.
- It's okay if some files don't exist yet. Create them when you need them.
- Follow the input/output formats in `docs/interfaces.md`.

## 2. Initial setup (do this once)

### Step 1: Clone the repository

Open a terminal and run:

```bash
git clone https://github.com/kaylinnvk/microaneurysm-segmentation.git
cd microaneurysm-segmentation
```

### Step 2: Create a Python environment

Make sure you have Python 3.12 installed.

On Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install dependencies

```bash
python -m pip install -e ".[dev]"
```

PyTorch installation instructions will be documented separately because they depend on the training platform (local, Colab, Kaggle, or university GPU).

If using VS Code, select the Python interpreter inside `.venv`.

## 3. Where should files go?

```text
microaneurysm-segmentation/
├── configs/                 # Experiment settings (YAML)
├── data/
│   ├── raw/                 # Original datasets (not uploaded)
│   ├── processed/           # Generated data (not uploaded)
│   └── splits/              # Shared train/val/test splits
├── src/
│   ├── data_processing/     # Dataset loading and preprocessing
│   ├── models/              # Neural network architectures
│   ├── selection/           # Patch selection methods
│   ├── training/            # Model training code
│   ├── evaluation/          # Evaluation metrics
│   └── pipeline.py          # Connects everything
├── notebooks/               # Exploration and Colab/Kaggle notebooks
├── scripts/                 # Scripts for running project tasks
├── tests/                   # Automated tests
├── docs/                    # Documentation
├── results/                 # Small, shareable result summaries
└── outputs/                 # Checkpoints, predictions, logs (ignored)
```

**Keep implementation code in `src/`.**

Use notebooks for exploration, visualization, or launching training. Once code is working, move reusable functions into `src/` so other members can import them.

Avoid hardcoding your personal dataset paths in Python files. Use the configuration files in `configs/` instead.

## 4. What should I save?

### Save to GitHub

- Python source code (`.py`)
- YAML configurations (`.yaml`)
- Documentation (`.md`)
- Tests
- Useful notebooks (`.ipynb`)
- Dataset split CSVs
- Small, finalized experiment summaries in `results/`

### Do NOT upload to GitHub

- Raw DDR or IDRiD images and masks
- Generated training patches and large processed datasets
- Trained model weights (`.pth`, `.pt`, `.ckpt`)
- Large prediction files
- Temporary logs and caches
- Passwords, API tokens, or credentials

Store these larger files in `data/` or `outputs/`, which are excluded from Git.

**Important:** Files excluded by `.gitignore` remain on your own computer or training platform. They are not automatically shared with teammates.

If someone needs a trained model, upload the checkpoint to an agreed shared storage location and provide the filename, link, and associated configuration.

## 5. How to work on a task (Git workflow)

**Never develop directly on `main`.**

`main` should contain working, reviewed code.

### Step 1: Get the latest code

Before starting a new task:

```bash
git switch main
git pull origin main
```

Do this when you have no uncommitted work. If Git warns about local changes, don't discard them; commit or stash them first.

### Step 2: Create your own branch

```bash
git switch -c feature/your-task-name
```

Examples:

```text
feature/data-loader
feature/coarse-unet
feature/patch-unet
feature/selector
feature/patch-extraction
fix/mask-loading
```

Use a new branch for each task, rather than keeping one branch for the entire semester.

### Step 3: Write your code

Work on your assigned component.

Keep changes focused. For example, if you're implementing the coarse U-Net, avoid editing the selector or data-processing code unnecessarily.

### Step 4: Test your changes

Run the available tests:

```bash
python -m pytest
```

When testing new modules, use small samples first. You should not need to train a full neural network just to verify that a function works.

If tests fail, fix them before opening a pull request, or clearly explain the known issue.

### Step 5: Commit your changes

First, check which files have changed:

```bash
git status
```

Stage only the files relevant to your task:

```bash
git add src/models/coarse_unet.py
```

Commit:

```bash
git commit -m "feat: implement coarse U-Net"
```

Examples of good commit messages:

```text
feat: add DDR dataset loader
feat: implement patch extraction
fix: correct mask resizing
test: add patch coordinate tests
docs: update setup instructions
```

Avoid messages like `update`, `stuff`, or `final final`.

**Before committing, always check that you're not accidentally including datasets, checkpoints, or unrelated files.**

### Step 6: Push your branch

For the first push:

```bash
git push -u origin feature/your-task-name
```

Replace `feature/your-task-name` with your actual branch.

For later pushes on the same branch:

```bash
git push
```

### Step 7: Open a Pull Request (PR)

On GitHub:

1. Open the repository.
2. Click **Compare & pull request** for your pushed branch, or open the **Pull requests** tab.
3. Set the target branch to `main`.
4. Describe what you implemented, how you tested it, and whether anything is unfinished.
5. Request a teammate to review it.

**Do not merge until the relevant teammate has reviewed the changes and the code is ready.**

### Step 8: Start your next task

After your PR is merged:

```bash
git switch main
git pull origin main
git switch -c feature/next-task
```

Now you have the latest project code and a fresh branch.

## 6. How to avoid merge conflicts

A merge conflict happens when Git cannot automatically combine changes, often because two people edited the same lines.

Follow these rules:

1. **One task = one feature branch.** Keep PRs small and focused.
2. **Avoid editing the same files simultaneously.** Coordinate changes to shared configurations, interfaces, and integration code.
3. **Pull the latest `main` before starting each new task.**
4. **Do not push directly to `main`.**
5. **Do not commit generated datasets or model checkpoints.**
6. **Tell the team when changing an interface.** Changing an expected tensor shape or function signature can break another member's code.
7. **Don't force-push or use `git reset --hard` to resolve problems unless you understand the consequences.**

If a PR reports a merge conflict, ask the relevant teammate to help resolve it rather than guessing which changes to delete.

## 7. Working with models and experiments

You may train locally, on Google Colab, Kaggle, or a university GPU cluster.

Regardless of platform:

- Keep reusable model and training code in `src/`.
- Keep configuration values in `configs/`.
- Save large checkpoints and generated outputs outside Git.
- Record the dataset, split, random seed, configuration, and model version.
- Use the shared evaluation procedures when comparing results.

Suggested workflow:

1. Implement the model in `src/models/`.
2. Implement its training logic in `src/training/`.
3. Run a quick test using small or dummy inputs.
4. Train the model using the chosen computing platform.
5. Save the checkpoint and training logs to persistent storage.
6. Evaluate using the agreed metrics.
7. Save a small finalized result summary in `results/`.
8. Commit the code and result summary through a PR.

**Do not assume files saved in Colab or Kaggle will automatically appear in GitHub or remain available after the session.**

## 8. Before opening a PR

Use this checklist:

- [ ] I worked on a feature branch, not `main`.
- [ ] My changes are related to one task.
- [ ] I followed the agreed module interfaces.
- [ ] I tested my code, or explained why testing is incomplete.
- [ ] I did not commit datasets, checkpoints, or credentials.
- [ ] I documented any new setup requirements or configuration settings.
- [ ] I explained what changed and what teammates need to know.

## 9. If you're unsure

**Ask before making large changes to shared code.**

It's better to clarify an interface or coordinate an edit early than to discover incompatible implementations during integration.

For Git mistakes or merge conflicts, don't delete files or force changes just to make the error disappear. Share the error message with the team so it can be resolved safely.

---

### Sharing trained model weights

Model checkpoints are not committed to GitHub.

After training a model:

1. Save the best validation checkpoint as a `.pth` file.
2. Upload it to the team's shared OneDrive folder.
3. Record its filename, configuration, dataset split, Git commit, and Drive link in `docs/checkpoints.md`.
4. Notify the team that the checkpoint is available.

To use another member's model, download the checkpoint to `outputs/checkpoints/` and load it using the corresponding model implementation.

Never overwrite an existing checkpoint with weights from a different experiment.

Keep important checkpoints in persistent storage, not only in temporary Colab or Kaggle sessions.

---

## Quick Git Cheat Sheet

| What you want to do | Command |
|---|---|
| See current changes | `git status` |
| Check current branch | `git branch --show-current` |
| Switch to main | `git switch main` |
| Download latest main | `git pull origin main` |
| Create a new task branch | `git switch -c feature/task-name` |
| Stage a file | `git add path/to/file.py` |
| Commit changes | `git commit -m "description"` |
| Push your branch | `git push -u origin feature/task-name` |
| Push subsequent changes | `git push` |

**Golden rule: Work on your own branch, test before pushing, and use pull requests to merge into `main`.**