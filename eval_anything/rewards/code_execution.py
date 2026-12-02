import os
import platform
import shutil
import subprocess
import sys
import tempfile

_sandbox_mode = "auto"
_sandbox_warned = False
_bwrap_probe: "tuple[bool, str] | None" = None  # cached (works, stderr) from _probe_bwrap

_BWRAP_ARGS = [
    "--ro-bind", "/", "/",
    "--tmpfs", "/tmp",
    "--tmpfs", "/home",
    "--tmpfs", "/run",
    "--dev", "/dev",
    "--proc", "/proc",
    "--unshare-all",
    "--die-with-parent",
]

def _set_child_limits():
    """POSIX rlimits for executed code (runs in the child before exec).

    Applied to both the plain subprocess and bwrap, whose sandbox inherits
    them: memory, process count (contains fork bombs) and output file size.
    """
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NPROC, (32, 32))
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 * 1024, 10 * 1024 * 1024))
    except (ValueError, OSError):
        pass


def _bwrap_command(script_path: str) -> list:
    """bwrap invocation for one script.

    The script lives in the host temp dir, which ``--tmpfs /tmp`` (or
    ``/home``) hides inside the sandbox, so it is bind-mounted read-only at its
    own path after the tmpfs mounts.
    """
    return [
        "bwrap", *_BWRAP_ARGS,
        "--ro-bind", script_path, script_path,
        sys.executable, "-I", "-u", script_path,
    ]


_USERNS_HINT = (
    "On Ubuntu 24.04+ this is usually the AppArmor restriction on unprivileged user "
    "namespaces (sysctl kernel.apparmor_restrict_unprivileged_userns)."
)


def set_sandbox_mode(mode: str):
    """Set sandbox mode: 'auto', 'docker', 'bwrap', or 'none'."""
    valid = ("auto", "docker", "bwrap", "none")
    if mode not in valid:
        raise ValueError(f"sandbox must be one of {valid}, got {mode!r}")
    global _sandbox_mode, _sandbox_warned
    _sandbox_mode = mode
    _sandbox_warned = False


def _probe_bwrap() -> "tuple[bool, str]":
    """Check once that bwrap can run a script file exactly as real runs do.

    Any setup failure (user namespaces blocked by AppArmor, the script not
    visible inside the sandbox, ...) makes every run exit non-zero, which reads
    as "the tests failed", so all code would silently score 0. The probe goes
    through ``_bwrap_command`` with a real temp file to catch all of these.
    """
    global _bwrap_probe
    if _bwrap_probe is None:
        temp_path = None
        try:
            fd, temp_path = tempfile.mkstemp(suffix=".py", prefix="eval_probe_")
            with os.fdopen(fd, "w") as f:
                f.write("pass\n")
            result = subprocess.run(
                _bwrap_command(temp_path),
                capture_output=True,
                timeout=30,
                cwd="/tmp",
                preexec_fn=_set_child_limits,
            )
            detail = result.stderr.decode(errors="replace").strip()[:500]
            _bwrap_probe = (result.returncode == 0, detail or f"exit code {result.returncode}")
        except (OSError, subprocess.SubprocessError) as e:
            _bwrap_probe = (False, str(e))
        finally:
            if temp_path is not None:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass
    return _bwrap_probe


def _detect_sandbox() -> str:
    global _sandbox_warned
    if _sandbox_mode != "auto":
        return _sandbox_mode
    if platform.system() != "Windows" and shutil.which("bwrap"):
        ok, detail = _probe_bwrap()
        if ok:
            return "bwrap"
        if not _sandbox_warned:
            print(
                f"\n  WARNING: bwrap is installed but cannot run code in a sandbox ({detail}).\n"
                f"  {_USERNS_HINT}\n"
                "  Falling back to UNSANDBOXED execution. Use --sandbox docker for isolation.\n",
                flush=True,
            )
            _sandbox_warned = True
    return "none"


def execute_code(code: str, test_code: str, timeout: int = 10) -> float:
    score, _reason = execute_code_detailed(code, test_code, timeout)
    return score


def execute_code_detailed(code: str, test_code: str, timeout: int = 10) -> tuple[float, str]:
    full_code = code + "\n" + test_code
    sandbox = _detect_sandbox()
    if sandbox == "docker":
        return _execute_docker(full_code, timeout)
    if sandbox == "bwrap":
        ok, detail = _probe_bwrap()
        if not ok:
            raise RuntimeError(
                f"sandbox 'bwrap' was requested but bubblewrap cannot run code in a sandbox here: {detail}. "
                f"{_USERNS_HINT}"
            )
        return _execute_bwrap(full_code, timeout)

    global _sandbox_warned
    if not _sandbox_warned:
        print(
            "\n  WARNING: Running model-generated code WITHOUT sandbox.\n"
            "  Install bubblewrap (Linux: apt install bubblewrap) or use --sandbox docker.\n"
            "  No network blocking, no filesystem isolation.\n",
            flush=True,
        )
        _sandbox_warned = True
    return _execute_subprocess(full_code, timeout)


def _execute_subprocess(full_code: str, timeout: int) -> float:
    fd, temp_path = tempfile.mkstemp(suffix=".py", prefix="eval_exec_")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(full_code)

        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONPATH": "",
            "HOME": tempfile.gettempdir(),
            "TMPDIR": tempfile.gettempdir(),
        }
        if platform.system() == "Windows":
            env["SYSTEMROOT"] = os.environ.get("SYSTEMROOT", "")
            env["TEMP"] = tempfile.gettempdir()
            env["TMP"] = tempfile.gettempdir()

        kwargs = {}
        if platform.system() != "Windows":
            kwargs["preexec_fn"] = _set_child_limits

        result = subprocess.run(
            [sys.executable, "-u", temp_path],
            capture_output=True,
            timeout=timeout,
            env=env,
            cwd=tempfile.gettempdir(),
            **kwargs,
        )
        return (1.0, "pass") if result.returncode == 0 else (0.0, "fail")
    except subprocess.TimeoutExpired:
        return 0.0, "timeout"
    except Exception:
        return 0.0, "error"
    finally:
        try:
            os.unlink(temp_path)
        except OSError:
            pass


def _execute_bwrap(full_code: str, timeout: int) -> float:
    fd, temp_path = tempfile.mkstemp(suffix=".py", prefix="eval_exec_")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(full_code)

        result = subprocess.run(
            _bwrap_command(temp_path),
            capture_output=True,
            timeout=timeout,
            cwd="/tmp",
            preexec_fn=_set_child_limits,
        )
        return (1.0, "pass") if result.returncode == 0 else (0.0, "fail")
    except subprocess.TimeoutExpired:
        return 0.0, "timeout"
    except Exception:
        return 0.0, "error"
    finally:
        try:
            os.unlink(temp_path)
        except OSError:
            pass


def _execute_docker(full_code: str, timeout: int) -> tuple[float, str]:
    fd, temp_path = tempfile.mkstemp(suffix=".py", prefix="eval_exec_")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(full_code)

        result = subprocess.run(
            [
                "docker", "run", "--rm",
                "--network=none",
                "--memory=512m",
                "--cpus=1",
                "--pids-limit=64",
                "-v", f"{temp_path}:/code.py:ro",
                "python:3.11-slim",
                "python", "-u", "/code.py",
            ],
            capture_output=True,
            timeout=timeout + 10,
        )
        return (1.0, "pass") if result.returncode == 0 else (0.0, "fail")
    except subprocess.TimeoutExpired:
        return 0.0, "timeout"
    except Exception:
        return 0.0, "error"
    finally:
        try:
            os.unlink(temp_path)
        except OSError:
            pass
