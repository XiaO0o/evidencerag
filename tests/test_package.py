"""Smoke test for the project setup.

It fails if the package is not installed (see "Development setup" in docs/usage.md)
or if the build configuration stops including it.
"""

import evidencerag


def test_package_is_installed_and_importable():
    assert evidencerag.__version__
