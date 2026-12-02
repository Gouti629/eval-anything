"""Tests for sandboxed code execution."""
import platform

import pytest

from eval_anything.rewards.code_execution import (
    _detect_sandbox,
    execute_code,
    set_sandbox_mode,
)


class TestExecuteCode:
    def test_passing_code(self):
        assert execute_code("x = 1 + 1", "assert x == 2") == 1.0

    def test_failing_code(self):
        assert execute_code("x = 1 + 1", "assert x == 3") == 0.0

    def test_syntax_error(self):
        assert execute_code("def f(:", "assert True") == 0.0

    def test_timeout(self):
        code = "while True: pass"
        assert execute_code(code, "", timeout=2) == 0.0

    def test_runtime_error(self):
        assert execute_code("1/0", "") == 0.0

    def test_import_works(self):
        code = "import math\nx = math.sqrt(4)"
        assert execute_code(code, "assert x == 2.0") == 1.0

    def test_list_test_code_joined(self):
        """code_exec scorer joins list ground_truth before calling execute_code,
        but execute_code itself takes a string."""
        tests = "\n".join(["assert 1 == 1", "assert 2 == 2"])
        assert execute_code("", tests) == 1.0

    def test_empty_code_empty_test(self):
        assert execute_code("", "") == 1.0


class TestCodeExecutionIsolation:
    """Verify intended restrictions of the execution environment.

    These tests document restrictions, NOT proof of secure sandboxing.
    A subprocess with restricted env vars does not prevent a determined
    adversary from accessing the host. Real sandbox security requires
    OS-level isolation (containers, seccomp, etc.).
    """

    def test_no_pythonpath_leaks(self):
        code = "import os\nassert os.environ.get('PYTHONPATH', '') == ''"
        assert execute_code(code, "") == 1.0

    def test_cwd_is_temp(self):
        import tempfile
        tmp = tempfile.gettempdir()
        code = f"import os\nassert os.getcwd().startswith({tmp!r})"
        assert execute_code(code, "") == 1.0

    def test_cannot_read_project_files_by_relative_path(self):
        code = "open('pyproject.toml').read()"
        assert execute_code(code, "") == 0.0

    def test_infinite_loop_times_out(self):
        code = "while True: pass"
        assert execute_code(code, "", timeout=2) == 0.0

    @pytest.mark.skipif(platform.system() == "Windows", reason="os.fork not available on Windows")
    def test_fork_bomb_contained(self):
        code = "import os\nfor _ in range(1000): os.fork()"
        assert execute_code(code, "", timeout=3) == 0.0


class TestSandboxMode:
    def setup_method(self):
        set_sandbox_mode("auto")

    def teardown_method(self):
        set_sandbox_mode("auto")

    def test_set_mode_none(self):
        set_sandbox_mode("none")
        assert _detect_sandbox() == "none"

    def test_set_mode_docker(self):
        set_sandbox_mode("docker")
        assert _detect_sandbox() == "docker"

    def test_set_mode_bwrap(self):
        set_sandbox_mode("bwrap")
        assert _detect_sandbox() == "bwrap"

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="sandbox must be one of"):
            set_sandbox_mode("invalid")

    def test_auto_returns_valid(self):
        set_sandbox_mode("auto")
        result = _detect_sandbox()
        assert result in ("docker", "bwrap", "none")

    def test_unsandboxed_still_works(self):
        set_sandbox_mode("none")
        assert execute_code("x = 1 + 1", "assert x == 2") == 1.0


class TestBwrapProbe:
    """bwrap installed but unable to create namespaces (Ubuntu 24.04+ AppArmor default)
    must not make every program "fail"; simulated here so it runs on any OS."""

    @pytest.fixture
    def linux_with_bwrap(self, monkeypatch):
        import subprocess

        from eval_anything.rewards import code_execution as ce

        monkeypatch.setattr(ce, "_bwrap_probe", None)
        monkeypatch.setattr(ce, "_sandbox_warned", False)
        monkeypatch.setattr(ce, "_sandbox_mode", "auto")
        monkeypatch.setattr(ce.platform, "system", lambda: "Linux")
        monkeypatch.setattr(ce.shutil, "which", lambda name: "/usr/bin/bwrap")
        calls = []

        def install(returncode, stderr=b""):
            def fake_run(cmd, **kw):
                calls.append(cmd)
                return subprocess.CompletedProcess(cmd, returncode, b"", stderr)
            monkeypatch.setattr(ce.subprocess, "run", fake_run)
            return calls

        return ce, install

    def test_broken_bwrap_falls_back_to_none(self, linux_with_bwrap, capsys):
        ce, install = linux_with_bwrap
        install(1, b"bwrap: setting up uid map: Permission denied")
        assert ce._detect_sandbox() == "none"
        out = capsys.readouterr().out
        assert "cannot run code in a sandbox" in out and "uid map" in out

    def test_working_bwrap_is_used(self, linux_with_bwrap):
        ce, install = linux_with_bwrap
        calls = install(0)
        assert ce._detect_sandbox() == "bwrap"
        assert calls[0][0] == "bwrap" and "--unshare-all" in calls[0]

    def test_probe_runs_a_script_file_like_real_runs(self, linux_with_bwrap):
        """A `-c pass` probe passed on CI while every real script was invisible
        inside the sandbox; the probe must use the same command as real runs."""
        ce, install = linux_with_bwrap
        calls = install(0)
        ce._probe_bwrap()
        cmd = calls[0]
        assert "-c" not in cmd
        script = cmd[-1]
        assert script.endswith(".py")
        assert cmd == ce._bwrap_command(script)

    def test_script_bind_mounted_after_tmpfs(self):
        """The script sits in the host temp dir, which --tmpfs /tmp hides; it must be
        bind-mounted at its own path *after* the tmpfs mounts to be visible."""
        from eval_anything.rewards.code_execution import _bwrap_command

        cmd = _bwrap_command("/tmp/eval_exec_abc.py")
        bind = cmd.index("--ro-bind", cmd.index("--tmpfs"))
        assert cmd[bind:bind + 3] == ["--ro-bind", "/tmp/eval_exec_abc.py", "/tmp/eval_exec_abc.py"]
        last_tmpfs = max(i for i, a in enumerate(cmd) if a == "--tmpfs")
        assert bind > last_tmpfs
        assert cmd[-1] == "/tmp/eval_exec_abc.py"

    def test_probe_runs_once(self, linux_with_bwrap):
        ce, install = linux_with_bwrap
        calls = install(1, b"denied")
        ce._detect_sandbox()
        ce._detect_sandbox()
        assert len(calls) == 1

    def test_explicit_bwrap_that_cannot_start_raises(self, linux_with_bwrap):
        ce, install = linux_with_bwrap
        install(1, b"bwrap: No permissions to create new namespace")
        ce.set_sandbox_mode("bwrap")
        try:
            with pytest.raises(RuntimeError, match="cannot run code in a sandbox"):
                ce.execute_code_detailed("x = 1", "assert x == 1")
        finally:
            ce.set_sandbox_mode("auto")

    def test_missing_bwrap_never_probes(self, linux_with_bwrap, monkeypatch):
        ce, install = linux_with_bwrap
        calls = install(0)
        monkeypatch.setattr(ce.shutil, "which", lambda name: None)
        assert ce._detect_sandbox() == "none"
        assert calls == []
