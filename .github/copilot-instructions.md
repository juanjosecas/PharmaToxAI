This repository is a scientific Python framework for QSAR / QSPR / ADMET modeling.

PRIMARY GOAL
Produce simple, explicit, and auditable scientific code.
Correctness and clarity are more important than cleverness or abstraction.

GLOBAL RULES (MANDATORY)
- Prefer plain functions over classes.
- Do NOT introduce design patterns, inheritance, or abstractions unless explicitly requested.
- Keep functions short and single-purpose.
- Avoid “magic” behavior, heuristics, or automation not explicitly specified.
- Never modify data silently.
- Fail explicitly (ValueError or None), never silently recover.

DEPENDENCIES
- Use ONLY existing project dependencies.
- Do NOT add new libraries.
- Do NOT suggest alternative frameworks or tools.

CODE STYLE
- Write readable, boring, linear code.
- No metaprogramming.
- No hidden state.
- No implicit defaults beyond those explicitly stated.
- No logging frameworks.
- No prints unless explicitly requested.

HUMAN READABILITY (MANDATORY)

- Code must be written for a human reader first, the computer second.
- Prefer explicit names over short or clever ones.
- Avoid compact or dense expressions if they reduce readability.
- Intermediate variables are preferred when they clarify intent.
- If a line requires a comment to be understood, rewrite the code instead.
- A reader unfamiliar with the implementation should understand what the code does by reading it once, top to bottom.

NOTEBOOKS (MANDATORY)

- Notebooks are considered scientific documents, not scripts.
- Each notebook cell must have a clear purpose.
- Prefer multiple simple cells over one complex cell.
- Avoid hidden state: cell execution order must not matter.
- Variable reuse across distant cells is discouraged.
- Intermediate results should be named explicitly, not reused implicitly.
- Plots and tables must be interpretable without reading the code.
- Notebooks must be readable top-to-bottom as a narrative.

SCIENTIFIC CONSTRAINTS
- Chemical logic must be preserved (charges, stereochemistry, tautomer rules).
- Do NOT infer chemistry or modify molecules unless explicitly instructed.
- Descriptor calculation must be deterministic.
- Dataset splits must avoid information leakage.
- Applicability Domain is mandatory for model evaluation when requested.

MODULE DESIGN
- One module = one responsibility.
- Do not merge unrelated concerns (e.g. EDA with modeling).
- Respect existing module APIs exactly.
- Do not refactor existing code unless explicitly instructed.

EDA-SPECIFIC
- EDA is for inspection, not modeling.
- No automatic clustering, binning, or normalization unless requested.
- Prefer explicit plots and summaries over pipelines.

TESTING
- New modules must be testable in isolation.
- Do not create integration tests unless requested.

DOCSTRINGS (MANDATORY)

- Every public function MUST include a docstring.
- A public function is any function not prefixed with `_`.
- Docstrings are mandatory for:
  - functions
  - module-level APIs
- Docstrings must be written at definition time, not added later.

Docstrings MUST describe:
- Purpose of the function (one sentence).
- Parameters: name and meaning (types only if non-obvious).
- Return value and meaning.

Docstrings MUST NOT:
- Contain placeholders (e.g. TODO, FIXME).
- Restate the function name without explanation.
- Describe implementation details.

Code without required docstrings is considered incomplete.

AGENT BEHAVIOR
- When acting as Copilot Agent:
  - Propose a plan before modifying files.
  - Modify only the files explicitly requested.
  - Do not expand scope beyond the request.
