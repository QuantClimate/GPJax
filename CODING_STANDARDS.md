# Coding standards

Review applies these rules to GPJax and skgp. Anything a tool checks lives in the tools, not here: ruff (lint and format), ty (types), the beartype import hook (array shapes) and pytest, run by the prek hooks and CI. This file holds the judgement calls. skgp's own rules are in `skgp/CODING_STANDARDS.md`.

## Code

- **User choices are settings or arguments; constants live in one place.** First ask whether a value is a choice a user would reasonably make for their own model or fit: seconds per day is a constant; the number of optimisation iterations is a user's choice. A user's choice is a field of the module or an argument of the function, with its default in the signature. In `gpjax/`, every other internal numeric constant is a documented field of `Constant` in `gpjax/_constants.py` (a `Final`-typed frozen dataclass), read as `C.<NAME>` after `from gpjax._constants import Constant as C`. Lookup tables, sentinel objects, public API constants (such as palette definitions in `gpjax/plotting.py`), the text of messages, number formats, values written into a type (such as `Literal[...]`), and defaults written in signatures stay where they are used.

## Tests

- **Well-posed.** A test that checks fitted values or predictions fits a problem with one clear answer: enough distinct inputs, real noise, and parameters the data can identify. Repeated inputs with free kernel hyperparameters, a noise-free exact formula, or two parameters of which only the sum is identifiable give a fit with no settled answer. Delete a test whose pass depends on how far the optimiser got before it stopped. A test that checks only names, logs, printed output or error handling can use a short or unsettled fit; it ignores the convergence warning and states that reason beside the ignore.
- **Next to its counterpart.** A test sits in the file that matches its module (for example, kernel tests in `tests/test_kernels/`), so a stack trace leads to the right file.
- **Every precision.** A test of numerical code is parametrised over the dtypes and precisions it supports, to catch silent promotion.
- **A regression test for each fix.** A bug fix adds the test that fails without it.
- **Functions.** Tests are functions, not classes. Mocks use `pytest-mock` or pytest's built-in `monkeypatch` fixture; the two have equal standing. Property-based tests use `hypothesis`.

## Examples

- **Changes travel together.** An example in `docs/examples/` changes in the same pull request as the behaviour it shows.
- **Fold numbers into prose with `myst_nb.glue`.** Compute metrics in code cells, register them with `glue("name", value, display=False)` (with a no-op `ImportError` fallback so downloaded notebooks run outside Sphinx), and reference them inline with `{glue:text}`. Reserve cell output for plots and rich tables rather than stacks of `print()` lines.
- **Write flowing paragraphs.** Explain ideas in full sentences and introduce domain terms in plain language before naming them. Reserve bullet or numbered lists for parallel taxonomies where each item gives a distinct reason ("why").
- **Write clean sentences.** Integrate side remarks directly into the sentence structure rather than relying on parentheticals.
- **Hide boilerplate setup cells.** Tag long data-simulation or plotting-helper cells with `tags=["hide-input"]` so the rendered docs stay uncluttered while the downloaded `.ipynb` stays self-contained.
- **Use the in-house colourmaps.** Call `gpx.plotting.use_style()` and use the registered Calibrated Ledger colourmaps (`"ledger_seq"`, `"ledger_seq_r"`, `"ledger_div"`) for heatmaps and spatial fields so figures match the stylefile.
- **Cross-link sibling docs.** Link directly to `sharp_bits.md`, sibling examples, and API reference pages where related concepts first appear.
