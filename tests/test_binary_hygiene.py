"""Binary hygiene, Mach-O signature, NEON ISA, and privacy/secret leak checks."""

from __future__ import annotations

import pathlib
import re
import subprocess

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BINARY = REPO_ROOT / "dist" / "kalman_arm64"

PRIVATE_PATH_RE = re.compile(r"/Users/[A-Za-z0-9_.-]+|/home/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+|\$HOME/dotfiles")
PERSONAL_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com)[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

TEXT_SUFFIXES = {
    ".py",
    ".c",
    ".h",
    ".sh",
    ".md",
    ".json",
    ".do",
    ".toml",
    ".txt",
    ".yml",
    ".yaml",
}


def test_binary_exists_and_size_under_64kib() -> None:
    assert BINARY.is_file(), f"Missing binary: {BINARY}"
    size = BINARY.stat().st_size
    assert 0 < size <= 65536, f"Binary size {size} B exceeds 65536 B (64 KiB) budget"


def test_zero_external_symbols_nm_u() -> None:
    res = subprocess.run(["nm", "-u", str(BINARY)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"nm -u failed with exit {res.returncode}: {res.stderr}"
    assert res.stdout.strip() == "", f"Unexpected external symbols in {BINARY}:\n{res.stdout}"


def test_codesign_valid() -> None:
    res = subprocess.run(["codesign", "-vvv", str(BINARY)], capture_output=True, text=True, check=False)
    combined = res.stdout + "\n" + res.stderr
    assert res.returncode == 0 and "valid on disk" in combined, f"codesign failed:\n{combined}"


def test_neon_opcodes_present_and_no_invalid_words() -> None:
    res = subprocess.run(["otool", "-tvj", str(BINARY)], capture_output=True, text=True, check=True)
    disasm = res.stdout
    # Confirm zero unencoded/illegal .long instruction words
    bad_long = [ln for ln in disasm.splitlines() if "\t.long\t" in ln]
    assert bad_long == [], f"Illegal instruction words in disassembly:\n{bad_long[:10]}"

    # Confirm genuine 128-bit NEON FP64 SIMD opcodes are emitted
    for opcode in ("fmla.2d", "fmls.2d", "fmul.2d", "fadd.2d", "faddp.2d", "dup.2d"):
        assert opcode in disasm, f"Expected 128-bit NEON FP64 opcode `{opcode}` missing from binary"


def test_zero_mov_reg_sp_or_xzr_in_disassembly() -> None:
    res = subprocess.run(["otool", "-tvj", str(BINARY)], capture_output=True, text=True, check=True)
    bad = [
        ln
        for ln in res.stdout.splitlines()
        if re.search(r"\bmov\s+x\d+,\s*(?:sp|xzr)\b", ln, flags=re.IGNORECASE)
    ]
    assert bad == [], "Forbidden `mov x*, sp/xzr` instruction found:\n" + "\n".join(bad[:10])


def test_no_private_local_paths_or_workflows() -> None:
    workflows_dir = REPO_ROOT / ".github" / "workflows"
    if workflows_dir.exists():
        wf_files = list(workflows_dir.glob("*"))
        assert wf_files == [], f"Unexpected GitHub Actions workflows present: {wf_files}"

    offenders: list[str] = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in {".git", "__pycache__", ".pytest_cache", "dist"} for part in path.parts):
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        # Skip this test file's own regex literal
        if path.resolve() == pathlib.Path(__file__).resolve():
            continue
        txt = path.read_text(encoding="utf-8", errors="ignore")
        for idx, line in enumerate(txt.splitlines(), start=1):
            if PRIVATE_PATH_RE.search(line) or PERSONAL_EMAIL_RE.search(line):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{idx}: {line.strip()[:100]}")
    assert offenders == [], "Hardcoded private paths or personal emails found:\n" + "\n".join(offenders[:15])
