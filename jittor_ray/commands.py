"""Format a Bash command for an unmodified Ray example without executing it."""

import hashlib
import shlex


def command(root, source, record):
    expected, args, _ = record
    path = root.resolve() / source
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Source differs from the recorded Ray example: {source}")
    return shlex.join(["python", str(path), *args])
