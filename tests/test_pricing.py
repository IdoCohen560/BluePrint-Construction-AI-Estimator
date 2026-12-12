"""Rough line pricing from a wall takeoff. Run: python tests/test_pricing.py (or pytest)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from web_core import _rough_line  # noqa: E402


def test_units_priced_from_the_takeoff():
    lf, ceiling = 100.0, 8.0  # 800 sq ft of wall
    assert _rough_line({"unit": "lf"}, 2.0, lf, ceiling) == (200.0, "100 LF")
    assert _rough_line({"unit": "sqft"}, 0.5, lf, ceiling) == (400.0, "800 sq ft")
    # 800 / 32 = 25 sheets; 800 / 30 rounds up to 27
    assert _rough_line({"unit": "sheet", "size_value": 32}, 12.0, lf, ceiling) == (300.0, "25 sheets")
    assert _rough_line({"unit": "sheet", "size_value": 30}, 1.0, lf, ceiling)[0] == 27.0


def test_volume_and_count_units_are_not_priced():
    for unit in ("cy", "each"):
        usd, qty = _rough_line({"unit": unit}, 185.0, 100.0, 8.0)
        assert usd is None and qty == f"quantity needed ({unit})"


if __name__ == "__main__":
    test_units_priced_from_the_takeoff()
    test_volume_and_count_units_are_not_priced()
    print("pricing tests passed")
