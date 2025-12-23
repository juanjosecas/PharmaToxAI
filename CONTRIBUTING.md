# Contributing to PharmaToxAI

We welcome contributions to PharmaToxAI! This document provides guidelines for contributing to the project.

## How to Contribute

1. **Fork the repository** on GitHub
2. **Clone your fork** locally
3. **Create a new branch** for your feature or bugfix
4. **Make your changes** and commit them with clear messages
5. **Push to your fork** and submit a pull request

## Development Setup

```bash
# Clone the repository
git clone https://github.com/juanjosecas/PharmaToxAI.git
cd PharmaToxAI

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .
```

## Code Style

- Follow PEP 8 style guidelines
- Use meaningful variable and function names
- Add docstrings to all functions and classes
- Keep functions focused and modular

## Testing

Before submitting a pull request:

1. Ensure all existing functionality still works
2. Add tests for new features
3. Run the example script: `python example.py`
4. Test notebooks if you modified them

## Documentation

- Update README.md if you add new features
- Add docstrings to new functions and classes
- Update notebooks if relevant
- Comment complex code sections

## Pull Request Guidelines

- Provide a clear description of the changes
- Reference any related issues
- Ensure code passes syntax checks
- Keep pull requests focused on a single feature/fix

## Reporting Issues

When reporting issues, please include:

- A clear description of the problem
- Steps to reproduce the issue
- Expected vs. actual behavior
- Python version and dependency versions
- Error messages and stack traces

## Feature Requests

We welcome feature requests! Please:

- Check if the feature already exists
- Provide a clear use case
- Explain why it would be valuable
- Suggest implementation approaches if possible

## Questions?

Open an issue with the "question" label for any questions about contributing.

Thank you for contributing to PharmaToxAI!
