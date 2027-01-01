"""Regression tests for Spec 23: 7(6) extraction, pre-flight CLI, and reproducibility hygiene."""
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.distributions.extract_distributions import parse_harte


def test_spec23_parse_harte_7_with_6_routes_to_thirteenth():
    """C:7(6), C:maj7(6), and C:min7(6) must preserve both seventh and thirteenth='13'."""
    c76 = parse_harte("C:7(6)", 0)
    assert c76 is not None
    assert c76.triad == "major"
    assert c76.seventh == "b7"
    assert c76.thirteenth == "13"

    cmaj76 = parse_harte("C:maj7(6)", 0)
    assert cmaj76 is not None
    assert cmaj76.triad == "major"
    assert cmaj76.seventh == "7"
    assert cmaj76.thirteenth == "13"

    cmin76 = parse_harte("C:min7(6)", 0)
    assert cmin76 is not None
    assert cmin76.triad == "minor"
    assert cmin76.seventh == "b7"
    assert cmin76.thirteenth == "13"

    # Plain 6th without a 7th still routes to seventh='bb7' for close-register maj6/min6 voicing
    cmaj6_paren = parse_harte("C:maj(6)", 0)
    assert cmaj6_paren is not None
    assert cmaj6_paren.seventh == "bb7"
    assert cmaj6_paren.thirteenth == "N"


def test_spec23_audit_preflight_cli_flags():
    """Verify --dist-dir and --overlap-cert flags are exposed on tools/audit_preflight.py."""
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "audit" / "audit_preflight.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--dist-dir" in res.stdout
    assert "--overlap-cert" in res.stdout
