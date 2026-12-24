#!/usr/bin/env bash
# Mandatory 6-Gate Local Verification Pipeline for kalman-silicon (100% local, $0 CI spend).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== Gate 1/6: Build raw ARM64 NEON binary & matched clang -O3 C baseline ==="
python3 silicon/build_kalman.py
clang -O3 -mcpu=native -Wall -Wextra -Werror -o baselines/c/kalman_c baselines/c/kalman_c.c -lm

echo ""
echo "=== Gate 2/6: Binary hygiene, codesign, nm -u, NEON opcodes & privacy scan ==="
uv run --with pytest pytest -q tests/test_binary_hygiene.py

echo ""
echo "=== Gate 3/6: Primary-source FRED dataset SHA-256 manifest verification ==="
python3 - <<'EOF'
import hashlib, json, pathlib

root = pathlib.Path(".")
manifest = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))

def check(entry: dict) -> None:
    p = root / entry["path"]
    assert p.is_file(), f"Missing data file: {p}"
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    assert got == entry["sha256"], f"SHA-256 mismatch for {p}: {got} != {entry['sha256']}"

for sid, entry in manifest["series"].items():
    check(entry)
for name, entry in manifest["derived_datasets"].items():
    check(entry)
print(f"PASS: Verified SHA-256 of {len(manifest['series'])} raw FRED CSVs and {len(manifest['derived_datasets'])} derived datasets.")
EOF

echo ""
echo "=== Gate 4/6: Class A mathematical parity (statsmodels + clang -O3 + StataNow 19.5 SE) ==="
uv run --with pytest --with statsmodels --with numpy --with pandas --with scipy pytest -q tests/test_parity.py

echo ""
echo "=== Gate 5/6: Ruff static lint across silicon/, scripts/, tests/ ==="
uvx ruff check silicon scripts tests

echo ""
echo "=== Gate 6/6: Zero-spend local CI guard (no hosted GitHub Actions workflows) ==="
if [ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ]; then
    "$HOME/dotfiles/bin/gh-actions-cost-guard" "$REPO_ROOT"
else
    if [ -d "$REPO_ROOT/.github/workflows" ] && [ -n "$(ls -A "$REPO_ROOT/.github/workflows" 2>/dev/null)" ]; then
        echo "FAIL: .github/workflows is non-empty"
        exit 1
    fi
    echo "BILLABLE: none"
fi

echo ""
echo "ALL 6 VERIFICATION GATES PASSED."
