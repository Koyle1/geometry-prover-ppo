"""Lean verification. Inputs from the dataset are trusted. Generated text is a tactic body."""
import os
import re
import signal
import subprocess
import textwrap
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Verdict:
    status: str
    detail: str = ""

    @property
    def reward(self):
        return float(self.status == "proved")


def prompt(row):
    return (
        "Complete the Lean 4 proof below. Return only the tactics that replace "
        "sorry, in a single lean4 code block. Do not repeat the declaration.\n"
        "```lean4\n" + row["context"] + "\n\ntheorem candidate " + row["statement"]
        + " := by\n  sorry\n```"
    )


def extract(text, statement):
    # Also handle a full declaration, but never compile the generated header.
    blocks = re.findall(r"```(?:lean4?)?[ \t]*\n(.*?)```", text, re.S | re.I)
    body = (blocks[-1] if blocks else text).strip("\n")
    header = "theorem candidate " + statement + " := by"
    if header in body:
        body = body.split(header, 1)[1]
    body = re.sub(r"^\s*by\b[ \t]*", "", body)
    return textwrap.dedent(body.strip("\n")).strip()


# This filter is a guardrail, not an operating-system sandbox.
BANNED = re.compile(
    r"\b(sorry\w*|admit|axiom|opaque|unsafe|partial|native_decide|run_\w*|"
    r"elab\w*|macro\w*|syntax|set_option|import|theorem|lemma|example|"
    r"def|instance|inductive|structure|namespace|section|end|initialize|"
    r"implemented_by|extern|IO|liftIO|eval\w*|ofReduceBool|ofReduceNat)\b"
    r'|[#`"«»]|/-|-/|[\x00-\x08\x0b-\x1f]'
)
STANDARD = {"propext", "Classical.choice", "Quot.sound"}


class Verifier:
    def __init__(self, project=None, timeout=20):
        self.cwd = Path(project).resolve() if project else Path(__file__).resolve().parents[1]
        self.cmd = (["lake", "env"] if project else []) + [
            "lean", "-M", "2048", "-T", "1000000", "--stdin"
        ]
        self.timeout = timeout
        self.version = subprocess.check_output(
            self.cmd[:-5] + ["--version"], cwd=self.cwd, text=True, timeout=60
        ).strip()

    def check(self, row, body):
        if not body or len(body) > 32768:
            return Verdict("rejected")
        # Strip Lean line comments from both the screened and compiled text.
        # Keep newlines so indentation and token boundaries stay intact.
        body = re.sub(r"--[^\n]*", "", body)
        if not body.strip() or BANNED.search(body):
            return Verdict("rejected")
        source = (
            row["context"] + "\n\ntheorem candidate " + row["statement"]
            + " := by\n" + textwrap.indent(body, "  ") + "\n#print axioms candidate\n"
        )
        with subprocess.Popen(
            self.cmd, cwd=self.cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, start_new_session=True,
        ) as proc:
            try:
                output, _ = proc.communicate(source, timeout=self.timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.communicate()
                return Verdict("timeout")
        if proc.returncode:
            if "unknown module prefix" in output or "object file" in output or proc.returncode < 0:
                raise RuntimeError(f"Lean environment failure: {output[-1000:]}")
            return Verdict("invalid", output[-1000:])
        if output.strip().endswith("'candidate' does not depend on any axioms"):
            return Verdict("proved")
        match = re.search(r"'candidate' depends on axioms: \[([^\]]+)\]\s*\Z", output)
        if match and {s.strip() for s in match[1].split(",")} <= STANDARD:
            return Verdict("proved")
        return Verdict("untrusted", output[-1000:])
