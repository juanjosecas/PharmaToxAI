#!/usr/bin/env python
"""
Script to replace special characters in notebook cells.
Replaces checkmark and cross symbols with ASCII alternatives.
"""
import json
import sys
from pathlib import Path


def replace_special_chars_in_notebooks(notebook_path):
    """
    Replace special characters in notebook cell content.
    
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
    replacements = {
        '✓': '[OK]',
        '✗': '[ERROR]',
        'archivo': 'file',
    }
    
    for cell in nb.get('cells', []):
        if cell.get('cell_type') == 'code':
            source = cell.get('source', [])
            new_source = []
            
            for line in source:
                original_line = line
                for old_char, new_char in replacements.items():
                    line = line.replace(old_char, new_char)
                
                new_source.append(line)
                if line != original_line:
                    modified = True
            
            if modified:
                cell['source'] = new_source
    
    if modified:
        with open(notebook_path, 'w', encoding='utf-8') as f:
            json.dump(nb, f, indent=1, ensure_ascii=False)
            f.write('\n')
    
    return modified


def main():
    """Replace special characters in all notebooks."""
    notebooks_dir = Path(__file__).parent.parent / 'notebooks'
    
    if not notebooks_dir.exists():
        print(f"Error: notebooks directory not found: {notebooks_dir}")
        sys.exit(1)
    
    notebook_files = list(notebooks_dir.glob('*.ipynb'))
    
    if not notebook_files:
        print(f"No notebooks found in {notebooks_dir}")
        sys.exit(0)
    
    print(f"Replacing special characters in {len(notebook_files)} notebooks...")
    
    modified_count = 0
    for nb_path in sorted(notebook_files):
        if replace_special_chars_in_notebooks(nb_path):
            print(f"  [MODIFIED] {nb_path.name}")
            modified_count += 1
        else:
            print(f"  [UNCHANGED] {nb_path.name}")
    
    print(f"\nCompleted: {modified_count} notebooks modified")
    return 0


if __name__ == '__main__':
    sys.exit(main())
