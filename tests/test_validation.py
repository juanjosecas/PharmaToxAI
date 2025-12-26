"""
Test script to validate PharmaToxAI code structure and syntax.

This script performs basic validation without requiring heavy dependencies.
"""

import os
import sys
import py_compile

def test_file_structure():
    """Test that all required files and directories exist."""
    print("Testing file structure...")
    
    required_files = [
        'README.md',
        'requirements.txt',
        'setup.py',
        'src/__init__.py',
        'src/curation/__init__.py',
        'src/curation/standardize.py',
        'src/features/__init__.py',
        'src/features/fingerprints.py',
        'src/features/descriptors.py',
        'src/models/__init__.py',
        'src/models/cleaning.py',
        'src/models/splitting.py',
        'src/models/training.py',
        'src/models/evaluation.py',
        'src/utils/__init__.py',
        'src/utils/dataset_info.py',
        'src/utils/load_data.py',
        'src/utils/preprocessing.py',
        'src/utils/splitting.py',
    ]
    
    required_dirs = [
        'src',
        'src/curation',
        'src/features',
        'src/models',
        'src/utils',
        'notebooks',
        'tests',
        'examples',
    ]
    
    missing_files = []
    missing_dirs = []
    
    for file in required_files:
        if not os.path.isfile(file):
            missing_files.append(file)
    
    for dir in required_dirs:
        if not os.path.isdir(dir):
            missing_dirs.append(dir)
    
    if missing_files:
        print(f"  ✗ Missing files: {missing_files}")
        return False
    
    if missing_dirs:
        print(f"  ✗ Missing directories: {missing_dirs}")
        return False
    
    print("  ✓ All required files and directories exist")
    return True


def test_python_syntax():
    """Test that all Python files have valid syntax."""
    print("\nTesting Python syntax...")
    
    python_files = [
        'src/__init__.py',
        'src/curation/__init__.py',
        'src/curation/standardize.py',
        'src/features/__init__.py',
        'src/features/fingerprints.py',
        'src/features/descriptors.py',
        'src/models/__init__.py',
        'src/models/cleaning.py',
        'src/models/splitting.py',
        'src/models/training.py',
        'src/models/evaluation.py',
        'src/utils/__init__.py',
        'src/utils/dataset_info.py',
        'src/utils/load_data.py',
        'src/utils/preprocessing.py',
        'src/utils/splitting.py',
        'setup.py',
        'examples/example.py',
    ]
    
    errors = []
    
    for file in python_files:
        try:
            py_compile.compile(file, doraise=True)
        except py_compile.PyCompileError as e:
            errors.append((file, str(e)))
    
    if errors:
        print("  ✗ Syntax errors found:")
        for file, error in errors:
            print(f"    - {file}: {error}")
        return False
    
    print(f"  ✓ All {len(python_files)} Python files have valid syntax")
    return True


def test_module_structure():
    """Test that modules have proper structure."""
    print("\nTesting module structure...")
    
    # Check that __init__.py files have __all__ or imports
    init_files = [
        'src/curation/__init__.py',
        'src/features/__init__.py',
        'src/models/__init__.py',
        'src/utils/__init__.py',
    ]
    
    for init_file in init_files:
        with open(init_file, 'r') as f:
            content = f.read()
            if '__all__' not in content and 'import' not in content:
                print(f"  ✗ {init_file} should define __all__ or have imports")
                return False
    
    print("  ✓ All __init__.py files have proper structure")
    return True


def test_documentation():
    """Test that basic documentation exists."""
    print("\nTesting documentation...")
    
    # Check README has content
    with open('README.md', 'r') as f:
        readme_content = f.read()
        if len(readme_content) < 100:
            print("  ✗ README.md is too short")
            return False
        
        required_sections = ['Installation', 'Usage', 'Features']
        missing_sections = [s for s in required_sections if s not in readme_content]
        
        if missing_sections:
            print(f"  ✗ README.md missing sections: {missing_sections}")
            return False
    
    # Check that notebooks exist
    notebook_files = [
        'notebooks/01_eda_chemical_space.ipynb',
        'notebooks/02_complete_workflow.ipynb',
    ]
    
    for nb_file in notebook_files:
        if not os.path.isfile(nb_file):
            print(f"  ✗ Missing notebook: {nb_file}")
            return False
    
    print("  ✓ Documentation is present and properly structured")
    return True


def main():
    """Run all tests."""
    print("=" * 60)
    print("PharmaToxAI Validation Tests")
    print("=" * 60)
    
    tests = [
        test_file_structure,
        test_python_syntax,
        test_module_structure,
        test_documentation,
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"  ✗ Test failed with exception: {e}")
            results.append(False)
    
    print("\n" + "=" * 60)
    print("Test Results")
    print("=" * 60)
    
    passed = sum(results)
    total = len(results)
    
    print(f"Passed: {passed}/{total}")
    
    if all(results):
        print("\n✓ All tests passed!")
        return 0
    else:
        print("\n✗ Some tests failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
