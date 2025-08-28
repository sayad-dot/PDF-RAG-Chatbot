#!/usr/bin/env python3
"""
Test script to verify all dependencies and services are working
for PDF RAG Chatbot project (venv-based setup)
"""
import sys
import subprocess
import importlib
import requests
from pathlib import Path


def test_imports():
    """Test if all required packages can be imported"""
    packages = [
        'streamlit', 'PyPDF2', 'fitz', 'PIL', 'sentence_transformers',
        'faiss', 'langchain', 'pytesseract', 'pdf2image', 'cv2',
        'tabula', 'camelot', 'ollama', 'pandas', 'numpy', 'requests'
    ]

    print("Testing package imports...")
    failed = []

    for package in packages:
        try:
            importlib.import_module(package)
            print(f"✓ {package}")
        except ImportError as e:
            print(f"✗ {package}: {e}")
            failed.append(package)

    if failed:
        print(f"\nFailed imports: {failed}")
        return False
    else:
        print("\n✓ All packages imported successfully!")
        return True


def test_directories():
    """Test if all required directories exist"""
    print("\nTesting directory structure...")
    base_dir = Path(__file__).parent

    required_dirs = [
        'src', 'utils', 'data', 'data/pdfs', 'data/processed',
        'data/vector_store', 'models'
    ]

    all_good = True
    for dir_name in required_dirs:
        dir_path = base_dir / dir_name
        if dir_path.exists():
            print(f"✓ {dir_name}")
        else:
            print(f"✗ {dir_name} - missing")
            all_good = False

    return all_good


def test_system_deps():
    """Test system dependencies"""
    print("\nTesting system dependencies...")

    commands = [
        ('tesseract', ['tesseract', '--version']),
        ('pdftoppm', ['pdftoppm', '-h']),
    ]

    all_good = True
    for name, cmd in commands:
        try:
            result = subprocess.run(cmd, capture_output=True, timeout=5)
            if result.returncode == 0 or 'help' in result.stderr.decode().lower():
                print(f"✓ {name}")
            else:
                print(f"✗ {name} - not working properly")
                all_good = False
        except (subprocess.TimeoutExpired, FileNotFoundError):
            print(f"✗ {name} - not found")
            all_good = False

    return all_good


def test_ollama():
    """Test if Ollama service is running"""
    print("\nTesting Ollama service...")
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            print("✓ Ollama service is running")

            models = response.json()
            if models.get('models'):
                print(f"✓ Available models: {[m['name'] for m in models['models']]}")
            else:
                print("⚠ No models downloaded yet")
            return True
        else:
            print("✗ Ollama service not responding correctly")
            return False
    except requests.exceptions.RequestException as e:
        print(f"✗ Ollama service not reachable: {e}")
        print("Make sure to run: ollama serve")
        return False


if __name__ == "__main__":
    print("=== PDF RAG Chatbot Setup Test ===\n")

    tests = [
        ("Package Imports", test_imports),
        ("Directory Structure", test_directories),
        ("System Dependencies", test_system_deps),
        ("Ollama Service", test_ollama),
    ]

    all_passed = True
    for test_name, test_func in tests:
        print(f"\n--- {test_name} ---")
        if not test_func():
            all_passed = False

    print("\n" + "=" * 50)
    if all_passed:
        print("🎉 All tests passed! Your setup is ready.")
    else:
        print("❌ Some tests failed. Please fix the issues above.")
        sys.exit(1)

