#!/usr/bin/env python3
"""
Verify that all imports and function calls in notebooks exist in src/pharmatoxai.
"""
import json
import re
import os
import ast

def get_top_level_exports():
    """Extract all exports from __init__.py."""
    src_dir = "src/pharmatoxai"
    init_file = os.path.join(src_dir, '__init__.py')
    
    with open(init_file, 'r') as f:
        content = f.read()
    
    # Parse _EXPORTS dictionary using regex
    exports_match = re.search(r'_EXPORTS:\s*Dict\[str,\s*str\]\s*=\s*\{([^}]+)\}', content, re.DOTALL)
    if exports_match:
        exports_content = exports_match.group(1)
        entries = re.findall(r'"([^"]+)":\s*"([^"]+)"', exports_content)
        return dict(entries)
    return {}

def get_module_definitions(module_name):
    """Get all public functions and classes from a module file."""
    src_dir = "src/pharmatoxai"
    filepath = os.path.join(src_dir, f"{module_name}.py")
    
    if not os.path.exists(filepath):
        return set()
    
    with open(filepath, 'r') as f:
        try:
            tree = ast.parse(f.read())
            definitions = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    if not node.name.startswith('_'):
                        definitions.add(node.name)
            return definitions
        except Exception as e:
            print(f"Error parsing {filepath}: {e}")
            return set()

def verify_notebooks():
    """Verify all notebook imports."""
    # Get available exports and module definitions
    top_level_exports = get_top_level_exports()
    print(f"Found {len(top_level_exports)} top-level exports in __init__.py")
    
    src_dir = "src/pharmatoxai"
    module_definitions = {}
    for filename in os.listdir(src_dir):
        if filename.endswith('.py') and filename != '__init__.py':
            module_name = filename[:-3]
            definitions = get_module_definitions(module_name)
            module_definitions[module_name] = definitions
            print(f"Module {module_name}: {len(definitions)} definitions")
    
    # Check notebooks
    notebooks_dir = "notebooks"
    notebooks = [f for f in os.listdir(notebooks_dir) if f.endswith('.ipynb')]
    
    print("\n" + "="*70)
    print("NOTEBOOK IMPORT VERIFICATION")
    print("="*70)
    
    all_issues = []
    all_ok = []
    
    for nb_file in sorted(notebooks):
        nb_path = os.path.join(notebooks_dir, nb_file)
        with open(nb_path, 'r') as f:
            nb_data = json.load(f)
        
        nb_issues = []
        
        for cell_idx, cell in enumerate(nb_data.get('cells', [])):
            if cell.get('cell_type') == 'code':
                source = ''.join(cell.get('source', []))
                
                # Remove commented lines
                lines = [line for line in source.split('\n') if not line.strip().startswith('#')]
                source = '\n'.join(lines)
                
                # Pattern 1: from pharmatoxai import X
                for match in re.finditer(r'from\s+pharmatoxai\s+import\s+([^\n]+)', source):
                    imp_str = match.group(1).split('#')[0].strip()
                    imp_str = imp_str.replace('(', '').replace(')', '')
                    items = [x.strip() for x in imp_str.split(',')]
                    for item in items:
                        if item and item not in ['', '(', ')']:
                            if item in top_level_exports:
                                all_ok.append(f"from pharmatoxai import {item}")
                            else:
                                nb_issues.append({
                                    'cell': cell_idx,
                                    'import': f"from pharmatoxai import {item}",
                                    'item': item,
                                    'module': None,
                                    'issue': 'NOT_IN_TOP_LEVEL_EXPORTS'
                                })
                
                # Pattern 2: from pharmatoxai.module import X
                for match in re.finditer(r'from\s+pharmatoxai\.(\w+)\s+import\s+([^\n]+)', source):
                    module = match.group(1)
                    funcs_str = match.group(2).split('#')[0].strip()
                    funcs_str = funcs_str.replace('(', '').replace(')', '')
                    items = [x.strip() for x in funcs_str.split(',')]
                    for item in items:
                        if item and item not in ['', '(', ')']:
                            if module not in module_definitions:
                                nb_issues.append({
                                    'cell': cell_idx,
                                    'import': f"from pharmatoxai.{module} import {item}",
                                    'item': item,
                                    'module': module,
                                    'issue': 'MODULE_NOT_FOUND'
                                })
                            elif item not in module_definitions[module]:
                                nb_issues.append({
                                    'cell': cell_idx,
                                    'import': f"from pharmatoxai.{module} import {item}",
                                    'item': item,
                                    'module': module,
                                    'issue': 'FUNCTION_NOT_IN_MODULE'
                                })
                            else:
                                all_ok.append(f"from pharmatoxai.{module} import {item}")
                
                # Pattern 3: pharmatoxai.module.function()
                for match in re.finditer(r'pharmatoxai\.(\w+)\.(\w+)', source):
                    module, func = match.groups()
                    if module not in module_definitions:
                        nb_issues.append({
                            'cell': cell_idx,
                            'import': f"pharmatoxai.{module}.{func}",
                            'item': func,
                            'module': module,
                            'issue': 'MODULE_NOT_FOUND_IN_CALL'
                        })
                    elif func not in module_definitions[module]:
                        nb_issues.append({
                            'cell': cell_idx,
                            'import': f"pharmatoxai.{module}.{func}",
                            'item': func,
                            'module': module,
                            'issue': 'FUNCTION_NOT_IN_MODULE_CALL'
                        })
                    else:
                        all_ok.append(f"pharmatoxai.{module}.{func}")
        
        if nb_issues:
            print(f"\n{nb_file}:")
            for issue in nb_issues:
                all_issues.append({
                    'notebook': nb_file,
                    **issue
                })
                print(f"  Cell {issue['cell']}: ❌ {issue['import']} [{issue['issue']}]")
    
    # Print summary
    print("\n" + "="*70)
    if all_issues:
        print("❌ ISSUES FOUND")
        print("="*70)
        
        # Group by issue type
        by_type = {}
        for issue in all_issues:
            issue_type = issue['issue']
            if issue_type not in by_type:
                by_type[issue_type] = []
            by_type[issue_type].append(issue)
        
        for issue_type, issues in sorted(by_type.items()):
            print(f"\n{issue_type}:")
            unique = {}
            for issue in issues:
                key = (issue['item'], issue['module'])
                if key not in unique:
                    unique[key] = []
                unique[key].append(issue['notebook'])
            
            for (item, module), nbs in sorted(unique.items()):
                print(f"  - {item}")
                if module:
                    print(f"    Module: pharmatoxai.{module}")
                    if module in module_definitions:
                        available = sorted(module_definitions[module])
                        print(f"    Available in module: {', '.join(available[:10])}")
                        if len(available) > 10:
                            print(f"      ... and {len(available) - 10} more")
                print(f"    Used in: {', '.join(sorted(set(nbs)))}")
    else:
        print("✅ ALL IMPORTS ARE VALID!")
    
    print(f"\nSummary:")
    print(f"  Valid imports/calls: {len(set(all_ok))}")
    print(f"  Issues found: {len(all_issues)}")
    
    return all_issues

if __name__ == '__main__':
    import sys as _sys
    issues = verify_notebooks()
    _sys.exit(0 if not issues else 1)
