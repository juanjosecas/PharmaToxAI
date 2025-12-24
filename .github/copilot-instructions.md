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

AGENT BEHAVIOR
- When acting as Copilot Agent:
  - Propose a plan before modifying files.
  - Modify only the files explicitly requested.
  - Do not expand scope beyond the request.
