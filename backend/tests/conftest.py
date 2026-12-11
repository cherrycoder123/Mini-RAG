"""
Pytest configuration and fixtures.
"""
import os
import sys
import pytest

# Add backend/app to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app'))

# Load test environment
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env.test'), override=True)


@pytest.fixture
def sample_text():
    """Sample text for testing."""
    return "This is a test document. " * 100


@pytest.fixture
def sample_pdf_base64():
    """Sample PDF as base64 for testing."""
    import fitz
    import base64

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Test PDF content for testing.")
    pdf_bytes = doc.tobytes()
    doc.close()
    return base64.b64encode(pdf_bytes).decode('utf-8')