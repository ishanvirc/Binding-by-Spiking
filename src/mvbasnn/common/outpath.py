# keeps a script whose --out defaults to a tracked file from overwriting it on a bare run.
# path made absolute, git run from the repo root, so both sides agree on the file
from __future__ import annotations

import os
import subprocess
from typing import Optional

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))


def tracked_state(path: str) -> Optional[bool]:
    # True tracked, False untracked, None can't tell (no git, outside the repo, whatever)
    try:
        ap = os.path.abspath(path)
    except Exception:
        return None
    try:
        r = subprocess.run(["git", "ls-files", "--error-unmatch", "--", ap],
                           cwd=_REPO, capture_output=True, text=True)
    except OSError:
        return None
    if r.returncode == 0:
        return True
    if "did not match any file" in (r.stderr or "").lower():
        return False
    return None


def guard_default_out(parser, args, dest: str = "out") -> None:
    # refuse only when the value is still the parser default and that default is tracked.
    # an explicit --out goes through, some tracked outputs get regenerated on purpose
    value = getattr(args, dest, None)
    if value is None:
        return
    try:
        default = parser.get_default(dest)
    except Exception:
        default = None
    if default is None or os.path.abspath(str(value)) != os.path.abspath(str(default)):
        return
    require_untracked_out(str(value), flag="--" + dest.replace("_", "-"))


def require_untracked_out(path: str, flag: str = "--out") -> str:
    # a tracked file deleted on disk still counts as tracked
    state = tracked_state(path)
    if state is False:
        return path
    raise SystemExit(
        "refusing %s=%r: %s; pass %s with a path outside the tracked tree"
        % (flag, path,
           "it is a tracked artifact" if state else "tracked status unknown",
           flag))
