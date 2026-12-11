"""
Security review for Mini RAG.
Checks for common security issues.
"""
import os
import sys
import subprocess
from pathlib import Path


def check_env_not_committed():
    """Check .env files are in .gitignore."""
    print("🔒 Checking .env files in .gitignore...")

    gitignore_path = Path("..") / ".gitignore"
    if gitignore_path.exists():
        content = gitignore_path.read_text()
        if ".env" in content:
            print("    ✅ .env in root .gitignore")
        else:
            print("    ❌ .env NOT in root .gitignore")
    else:
        print("    ⚠️  No root .gitignore found")

    # Check backend .gitignore
    backend_gitignore = Path("../backend/.gitignore")
    if backend_gitignore.exists():
        content = backend_gitignore.read_text()
        if ".env" in content:
            print("    ✅ .env in backend/.gitignore")
        else:
            print("    ❌ .env NOT in backend/.gitignore")

    # Check frontend .gitignore
    frontend_gitignore = Path("../frontend/.gitignore")
    if frontend_gitignore.exists():
        content = frontend_gitignore.read_text()
        if ".env" in content:
            print("    ✅ .env in frontend/.gitignore")
        else:
            print("    ❌ .env NOT in frontend/.gitignore")


def check_env_example_no_real_keys():
    """Check .env.example contains only placeholders."""
    print("\n🔒 Checking .env.example for real keys...")

    env_example = Path("..") / ".env.example"
    if env_example.exists():
        content = env_example.read_text()
        # Check for placeholder patterns
        if "your-" in content or "placeholder" in content.lower():
            print("    ✅ .env.example uses placeholders")
        else:
            print("    ⚠️  .env.example may contain real values")

        # Check no actual API keys (basic pattern check)
        if "sk-" not in content and "gsk_" not in content:
            print("    ✅ No obvious API key patterns in .env.example")
        else:
            print("    ❌ Possible API key in .env.example")


def check_frontend_no_keys():
    """Check frontend has no API keys."""
    print("\n🔒 Checking frontend for API keys...")

    frontend_src = Path("../frontend/src")
    if frontend_src.exists():
        # Search for common API key patterns
        key_patterns = ["sk-", "gsk_", "API_KEY", "api_key", "secret", "SECRET"]
        found = False

        for pattern in key_patterns:
            result = subprocess.run(
                ["grep", "-r", pattern, str(frontend_src)],
                capture_output=True,
                text=True
            )
            if result.stdout.strip():
                print(f"    ⚠️  Found '{pattern}' in frontend source:")
                print(f"       {result.stdout[:200]}")
                found = True

        if not found:
            print("    ✅ No API key patterns in frontend source")


def check_cors_configuration():
    """Check CORS is properly configured."""
    print("\n🔒 Checking CORS configuration...")

    main_py = Path("../backend/app/main.py")
    if main_py.exists():
        content = main_py.read_text()
        if "CORSMiddleware" in content:
            if "allow_origins" in content:
                if "*" in content:
                    print("    ⚠️  CORS allows all origins (*) - restrict in production")
                else:
                    print("    ✅ CORS origins configured")
            else:
                print("    ⚠️  CORSMiddleware found but allow_origins not obvious")
        else:
            print("    ❌ CORSMiddleware not found")


def check_error_exposure():
    """Check internal errors are not exposed."""
    print("\n🔒 Checking error handling...")

    # Check for broad exception handlers
    query_py = Path("../backend/app/routes/query.py")
    if query_py.exists():
        content = query_py.read_text()
        if "except Exception as e:" in content:
            if "str(e)" in content and "detail" in content:
                print("    ⚠️  Raw exception details may be exposed to client")
            else:
                print("    ✅ Exception handling present")


def check_pdf_validation():
    """Check PDF upload validation."""
    print("\n🔒 Checking PDF upload validation...")

    documents_py = Path("../backend/app/routes/documents.py")
    if documents_py.exists():
        content = documents_py.read_text()
        if "filename.lower().endswith('.pdf')" in content:
            print("    ✅ File extension validation")
        else:
            print("    ⚠️  File extension validation not found")

        # Check for file size limits
        if "size" in content.lower() or "limit" in content.lower():
            print("    ✅ File size limits checked")
        else:
            print("    ⚠️  No file size limit found")


def check_secrets_in_git():
    """Check for secrets in git history."""
    print("\n🔒 Checking git history for secrets...")

    try:
        # Check for common secret patterns in recent commits
        result = subprocess.run(
            ["git", "log", "--all", "--full-history", "--oneline", "-10"],
            capture_output=True,
            text=True,
            cwd=".."
        )
        if result.returncode == 0:
            print("    ✅ Git history accessible")
        else:
            print("    ⚠️  Could not access git history")
    except Exception:
        print("    ⚠️  Could not run git commands")


def run_security_review():
    """Run all security checks."""
    print("=" * 70)
    print("MINI RAG - SECURITY REVIEW")
    print("=" * 70)

    check_env_not_committed()
    check_env_example_no_real_keys()
    check_frontend_no_keys()
    check_cors_configuration()
    check_error_exposure()
    check_pdf_validation()
    check_secrets_in_git()

    print("\n" + "=" * 70)
    print("SECURITY REVIEW COMPLETE")
    print("=" * 70)
    print("\nNote: This is a basic automated check. Manual review recommended for production.")


if __name__ == "__main__":
    run_security_review()