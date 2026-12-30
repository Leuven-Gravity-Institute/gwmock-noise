# Contributing to gwmock-noise

🎉 Thank you for your interest in contributing to `gwmock-noise`! Your ideas,
fixes, and improvements are welcome and appreciated.

Whether you’re fixing a typo, reporting a bug, suggesting a feature, or
submitting a pull request—this guide will help you get started.

## How to Contribute

<!-- prettier-ignore-start -->

1. Open an Issue

    - Have a question, bug report, or feature suggestion?
    [Open an issue](https://github.com/Leuven-Gravity-Institute/gwmock-noise/issues/new/choose)
    and describe your idea clearly.
    - Check for existing issues before opening a new one.

2. Fork and Clone the Repository

    ```shell
    git clone git@github.com:<username>/gwmock-noise.git
    cd gwmock-noise
    ```

3. Set Up Your Environment

    We recommend using uv to manage virtual environments for installing `gwmock-noise`.
    If you don't have uv installed, you can install it with pip. See the project pages for more details:

    - Install via pip: `pip install --upgrade pip && pip install uv`
    - Project pages: [uv on PyPI](https://pypi.org/project/uv/) | [uv on GitHub](https://github.com/astral-sh/uv)
    - Full documentation and usage guide: [uv docs](https://docs.astral.sh/uv/)

    ```shell
    # Create a virtual environment (recommended with uv)
    uv venv --python 3.13
    source .venv/bin/activate  # On Windows: .venv\Scripts\activate
    uv sync --group dev
    ```

4. Set Up Pre-commit Hooks

    We use **pre-commit** to ensure code quality and consistency.
    After installing dependencies, run:

    ```shell
    uv run prek install
    ```

    This ensures checks like code formatting, linting, and basic hygiene run automatically when you commit.

    Types are checked with [pyright](https://microsoft.github.io/pyright/), in CI for every pull
    request and by a commit hook:

    ```shell
    uv run --isolated --frozen --python 3.13 --extra frame --extra gwosc --extra hdf5 pyright
    ```

    The command gives the check an environment of its own with Python 3.13, whichever Python you use:
    h5py has no wheel for Python 3.15 yet, and the check fails where h5py, GWpy or LALSuite is missing.
    LALSuite has no wheels for Windows, so there skip the hook with `SKIP=pyright git commit ...` and
    leave the check to CI.

    Every file must pass pyright's default mode. The files listed under `strict` in `[tool.pyright]`
    (`pyproject.toml`) must also pass its strict mode. A new file that can pass it belongs on that
    list. Any change to the list has to be declared (see `suiteguard (spec)` below), so add the file in
    a pull request of its own after the one that brings the code.

    The parts of the package are in layers, and each imports only from the layers below its own: the
    command line and the shared conformance tests at the top, the simulators in the middle, the
    logging, the duty cycle and the version at the bottom. A commit hook checks this with
    [import-linter](https://import-linter.readthedocs.io/), and pre-commit.ci runs it for every pull
    request:

    ```shell
    uv run prek run import-linter --all-files
    ```

    The layers, and the five imports that are exceptions, are listed in `[tool.importlinter]`
    (`pyproject.toml`). Move code that two layers need to the lower one rather than adding an
    exception. A change to the list has to be declared (see `suiteguard (spec)` below), so it comes in
    a pull request of its own, before the code that needs it. For a new part of the package, add its
    name in parentheses, such as `(new_part)`, to the lowest layer that is above all it will import
    from: the parentheses let the check pass while the part does not exist yet.

    Inside the package, import from the module that defines a name, not from the package itself:
    `from gwmock_noise import X` can reach every layer, so the check refuses it.

    The check reads import statements, so it does not see code that is found by its name at run time (a
    function that a configuration names, or a module given to `importlib.import_module`), and it leaves
    out imports under `if TYPE_CHECKING:`. It skips a folder without an
    `__init__.py` and compiled modules; `tests/test_source_tree.py` fails on them.

5. Create a New Branch

    Give it a meaningful name like fix-typo-in-docs or feature-add-summary-option.

6. Make Changes

    - Write clear, concise, and well-documented code.
    - Follow [PEP 8](https://pep8.org/) style conventions.
    - Add or update unit tests when applicable.
    - **Keep changes atomic and focused**: one type of change per commit
      (e.g., do not mix refactoring with feature addition).

7. Run Tests

    Ensure that all tests pass before opening a pull request:

    ```shell
    uv run pytest
    ```

    A pull request is also judged by [suiteguard](https://github.com/isaac-cf-wong/suiteguard),
    with the rules and the tests as they are on `main` (`.github/workflows/suiteguard.yml`; settings
    under `[tool.suiteguard]` in `pyproject.toml`). It has three checks:

    - **suiteguard (base-tests)** runs `main`'s copy of `tests/` against the pull request's code,
      plus any test files the pull request adds. Every test that passes on `main` must also pass
      against the pull request; being skipped or not running at all counts as a failure. Editing or
      deleting a test in the pull request therefore does not change the tests that judge it, and a
      `conftest.py` added by the pull request is not used.
    - **suiteguard (coverage)** runs the pull request's own tests and compares each source file's
      line and branch coverage with its entry in `tests/coverage_baseline.json`. The coverage must
      equal the entry: a file whose coverage fell fails, and a file whose coverage rose needs its
      entry raised in the same pull request, so that the gain is kept. A new source file needs at
      least 95% line and branch coverage. A run in which any test fails fails the check. When it
      fails, its log shows the baseline it measured.
    - **suiteguard (spec)** compares the pull request with `main` and lists the ways it finds in which
      it weakens the checks: a removed test or assertion, an added skip, a loosened tolerance, a
      changed checker setting, and so on. Any change to the code of the test files that the default
      run leaves out as a whole (`checkers` in the settings) counts too, since the other two checks
      do not run them. Each must be declared in the spec-change record (`tests/spec_changes.toml`),
      in a pull request that changes no code. Two kinds of change may come with code once they are
      declared, since they often cannot be split from it: an added suppression comment (such as
      `# noqa`) and an added skip.

    To change behaviour that existing tests pin down, use two pull requests:

    1. A pull request that changes no code under `src/` (comments aside): it loosens or removes the
       assertions or tests that pin the old behaviour, and adds one entry per change, with its
       reason, to the spec-change record. If that lowers the coverage of a source file, lower its
       entry in `tests/coverage_baseline.json` too, and declare that as well.
    2. A pull request that changes the code and adds tests for the new behaviour.

    An entry names the item exactly as the check prints it, and entries already on `main` are never
    edited or removed:

    ```toml
    [[change]]
    item = "assert-removed: tests/test_spectral.py::test_name"
    reason = "Why the assertion no longer holds, and which test pins the new rule."
    ```

    The reference of the [spec check](https://isaac-cf-wong.com/suiteguard/api/spec_check/) describes
    every kind of item, how changed calls and their tolerances are compared, and what the check
    cannot see.

    The assertions that other packages share (`src/gwmock_noise/testing/`) are among the `checkers`
    too. They are code as well, so a pull request that changes the code or a docstring of a file there
    is refused even with an entry, whether the change weakens an assertion or not; editing comments is
    fine. To change the code there, first take the directory off `checkers` in a pull request of its own
    that declares it, and put it back afterwards. A new file there is not reported.

    Marking an existing test `integration` or `pipelines` takes it out of the default run, so it has
    to be declared too. The checks do not run the tests with those marks.

    You can run the checks locally, with `main` merged into your branch. These commands put a copy of
    `main` and their results in a new temporary directory:

    ```shell
    work=$(mktemp -d)
    git clone --quiet --branch main https://github.com/Leuven-Gravity-Institute/gwmock-noise.git "$work/main"
    uvx suiteguard@0.5.0 spec --base "$work/main" --head .
    UV_PYTHON=3.13 uvx suiteguard@0.5.0 base-tests --base "$work/main" --head . --work "$work/base-tests"
    UV_PYTHON=3.13 uvx suiteguard@0.5.0 coverage check --base "$work/main" --head . --work "$work/coverage"
    ```

    To write the coverage baseline for your branch, which also adds the entries of new source files:

    ```shell
    UV_PYTHON=3.13 uvx suiteguard@0.5.0 coverage update
    ```

    This measures with the pytest and coverage settings of your branch, while the check uses those of
    `main`. If your branch changes them, take the baseline that the check prints when it fails.

8. Open a Pull Request

    Clearly describe the motivation and scope of your change. Link it to the relevant issue if applicable.
    The pull request titles should match the [Conventional Commits spec](https://www.conventionalcommits.org/).

    **Pull request guidelines:**

    - Always use the provided [pull request template](.github/pull_request_template.md)
        and complete all relevant sections.
    - The pull request title must follow the Conventional Commits format, using the appropriate type prefix
        (for example, `feat:`, `fix:`, `docs:`, `refactor:`).
    - Keep each pull request focused on a single type of change (for example, do not mix refactoring with new
        features or documentation-only changes in the same PR).

<!-- prettier-ignore-end -->

## 💡 Tips

- Be kind and constructive in your communication.
- Keep PRs focused and atomic—smaller changes are easier to review.
- Document new features and update existing docs if needed.
- Tag your PR with relevant labels if you can.

## Licensing

By contributing, you agree that your contributions will be licensed under the
project’s 3-Clause BSD License.

---

Thanks again for being part of the `gwmock-noise` community!

---
