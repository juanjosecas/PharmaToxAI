#!/usr/bin/env python
"""
Script to clear outputs and execution counts from Jupyter notebooks.
This resets notebooks to a clean state for version control.
"""
import json
import sys
from pathlib import Path


def clear_notebook_outputs(notebook_path):
    """
    Clear all outputs and execution counts from a Jupyter notebook.
    
    Parameters
    ----------
    notebook_path : str or Path
        Path to the notebook file
        
    Returns
    -------
    bool
        True if notebook was modified, False otherwise
    """
    notebook_path = Path(notebook_path)
    
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    
    modified = False
    
    for cell in nb.get('cells', []):
        # Clear outputs
        if cell.get('outputs'):
            cell['outputs'] = []
            modified = True
        
        # Clear execution count
        if cell.get('execution_count') is not None:
            cell['execution_count'] = None
            modified = True
    
    if modified:
        with open(notebook_path, 'w', encoding='utf-8') as f:
            json.dump(nb, f, indent=1, ensure_ascii=False)
            f.write('\n')  # Add trailing newline
    
    return modified


def main():
    """Clear outputs from all notebooks in the notebooks directory."""
    notebooks_dir = Path(__file__).parent.parent / 'notebooks'
    
    if not notebooks_dir.exists():
        print(f"Error: notebooks directory not found: {notebooks_dir}")
        sys.exit(1)
    
    notebook_files = list(notebooks_dir.glob('*.ipynb'))
    
    if not notebook_files:
        print(f"No notebooks found in {notebooks_dir}")
        sys.exit(0)
    
    print(f"Clearing outputs from {len(notebook_files)} notebooks...")
    
    modified_count = 0
    for nb_path in sorted(notebook_files):
        if clear_notebook_outputs(nb_path):
            print(f"  [CLEARED] {nb_path.name}")
            modified_count += 1
        else:
            print(f"  [CLEAN] {nb_path.name}")
    
    print(f"\nCompleted: {modified_count} notebooks modified")
    return 0


if __name__ == '__main__':
    sys.exit(main())
