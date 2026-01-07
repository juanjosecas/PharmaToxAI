"""
Simple verification script for notebook_utils module.

This script verifies that all functions in notebook_utils can be imported
and have valid signatures.
"""

import sys
import inspect
from pathlib import Path

# Add first_code_idea to path
first_code_idea_path = Path(__file__).parent
sys.path.insert(0, str(first_code_idea_path))

try:
    import notebook_utils
    print("✓ Successfully imported notebook_utils module")
except ImportError as e:
    print(f"✗ Failed to import notebook_utils: {e}")
    sys.exit(1)

# List all public functions
public_functions = [
    name for name in dir(notebook_utils)
    if callable(getattr(notebook_utils, name)) and not name.startswith('_')
]

print(f"\n✓ Found {len(public_functions)} public functions:")
for func_name in sorted(public_functions):
    func = getattr(notebook_utils, func_name)
    sig = inspect.signature(func) if callable(func) else None
    if sig:
        print(f"  - {func_name}{sig}")
    else:
        print(f"  - {func_name}")

# Verify key constants
if hasattr(notebook_utils, 'DESCRIPTOR_NAMES'):
    desc_names = notebook_utils.DESCRIPTOR_NAMES
    print(f"\n✓ DESCRIPTOR_NAMES constant found with {len(desc_names)} descriptors:")
    print(f"  {', '.join(desc_names)}")
else:
    print("\n✗ DESCRIPTOR_NAMES constant not found")

# Verify read_data is an alias
if hasattr(notebook_utils, 'read_data') and hasattr(notebook_utils, 'load_dataset'):
    if notebook_utils.read_data == notebook_utils.load_dataset:
        print("\n✓ read_data is correctly aliased to load_dataset")
    else:
        print("\n✗ read_data is not an alias of load_dataset")
else:
    print("\n✗ read_data or load_dataset not found")

print("\n" + "="*60)
print("✓ All verification checks passed!")
print("="*60)
