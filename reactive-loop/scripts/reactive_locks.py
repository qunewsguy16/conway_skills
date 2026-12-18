"""Named locks for reactive_loop: claimed in one step before the first step, released on any exit.

A task lists the locks its run needs, for example LOCKS = ["gpu"] or ["nas"]. They are held two ways:

- Commands, for your own lock tool. Set environment variables (the syntax below is illustrative):
    REACTIVE_LOCK_ACQUIRE  for example "mylock acquire {name} --holder {holder}"; exit 0 means claimed
    REACTIVE_LOCK_RELEASE  for example "mylock release {name} --holder {holder}"
    REACTIVE_LOCK_RENEW    optional; run between steps every REACTIVE_LOCK_RENEW_S seconds (default 300).
                           Make the tool's lease longer than the longest single step.
  The template is split into words like a shell line and run without a shell; {name} and {holder} fill in
  whole words, so do not quote them.
- Without REACTIVE_LOCK_ACQUIRE: one lock file per name in REACTIVE_LOCK_DIR (default ~/.reactive_locks),
  created atomically. A busy or stale lock stops the run. It is never broken automatically.

Release runs on success, on failure, on Ctrl-C and on SIGTERM. A hard kill or power loss leaves the lock held:
the tool's lease, or removing the stale file by hand, covers that case.
"""
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path


def _alive(pid):
    if os.name == "nt":  # os.kill(pid, 0) would terminate the process on Windows
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class Locks:
    def __init__(self, names, label):
        self.names, self.held = list(names), []
        self.holder = f"{socket.gethostname()}:{os.getpid()}:{label}"
        env = os.environ
        self.acq, self.rel, self.ren = (env.get("REACTIVE_LOCK_ACQUIRE"), env.get("REACTIVE_LOCK_RELEASE"),
                                        env.get("REACTIVE_LOCK_RENEW"))
        self.every = float(env.get("REACTIVE_LOCK_RENEW_S", "300"))
        self.dir = Path(env.get("REACTIVE_LOCK_DIR") or Path.home() / ".reactive_locks")
        self.last_renew = time.time()

    def _cmd(self, template, name):
        try:
            words = [w.format(name=name, holder=self.holder) for w in shlex.split(template, posix=os.name != "nt")]
        except (KeyError, IndexError, ValueError) as e:  # a template with stray braces or quotes
            return subprocess.CompletedProcess([template], 2, "", f"bad lock command template: {e!r}")
        try:
            return subprocess.run(words, capture_output=True, text=True)
        except OSError as e:
            return subprocess.CompletedProcess(words, 127, "", repr(e))

    def _describe(self, path):
        try:
            info = json.loads(path.read_text())
        except (OSError, ValueError):
            return f"{path} (unreadable)"
        alive = _alive(info.get("pid", -1)) if info.get("host") == socket.gethostname() else None
        stale = f" It looks stale (pid {info.get('pid')} is gone): remove {path} if you are sure." if alive is False else ""
        return f"held by {info.get('holder')} since {time.ctime(info.get('since', 0))}.{stale}"

    def acquire(self):
        if self.acq and not self.rel:
            raise SystemExit("reactive_loop: REACTIVE_LOCK_ACQUIRE is set but REACTIVE_LOCK_RELEASE is not")
        for name in self.names:
            if self.acq:
                p = self._cmd(self.acq, name)
                if p.returncode != 0:
                    raise SystemExit(f"reactive_loop: lock {name!r} not claimed (exit {p.returncode}): "
                                     f"{(p.stdout + p.stderr).strip()[:500]}")
            else:
                self.dir.mkdir(parents=True, exist_ok=True)
                path = self.dir / f"{name}.lock"
                try:
                    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
                except FileExistsError:
                    raise SystemExit(f"reactive_loop: lock {name!r} is {self._describe(path)}") from None
                self.held.append(name)  # before writing, so an interruption here still releases it
                with os.fdopen(fd, "w") as f:
                    json.dump({"holder": self.holder, "host": socket.gethostname(), "pid": os.getpid(),
                               "since": time.time()}, f)
                continue
            self.held.append(name)

    def renew(self):
        if not (self.held and self.ren) or time.time() - self.last_renew < self.every:
            return
        for name in self.held:
            p = self._cmd(self.ren, name)
            if p.returncode != 0:
                raise SystemExit(f"reactive_loop: lost lock {name!r} (renew exit {p.returncode}); stopping so another "
                                 f"job is not run beside this one: {(p.stdout + p.stderr).strip()[:300]}")
        self.last_renew = time.time()

    def release(self):
        """Release every held lock; one failure never stops the others."""
        for name in reversed(self.held):
            try:
                if self.acq:
                    p = self._cmd(self.rel, name)
                    ok, why = p.returncode == 0, (p.stdout + p.stderr).strip()[:300]
                else:
                    path = self.dir / f"{name}.lock"
                    ok, why = True, ""
                    if path.exists() and json.loads(path.read_text()).get("holder") == self.holder:
                        path.unlink()
            except Exception as e:
                ok, why = False, repr(e)
            if not ok:
                print(f"reactive_loop: release of lock {name!r} failed; release it by hand: {why}", file=sys.stderr)
        self.held = []


@contextmanager
def held_locks(names, label):
    """Claim every named lock (all or none), yield, and release them however the block ends."""
    locks = Locks(names, label)
    if not locks.names:
        yield locks
        return
    def on_term(signum, frame):
        raise SystemExit(f"reactive_loop: stopped by signal {signum}")

    old = None
    try:
        old = signal.signal(signal.SIGTERM, on_term)
    except ValueError:  # not the main thread: SIGTERM cannot be caught here
        pass
    try:
        locks.acquire()
        yield locks
    finally:
        if old is not None:  # a second SIGTERM must not cut the release short
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        locks.release()
        if old is not None:
            signal.signal(signal.SIGTERM, old)
