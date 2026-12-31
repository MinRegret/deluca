"""The serial experiment API works without the parallel extra."""
from pathlib import Path
import subprocess
import sys
from textwrap import dedent

import pytest


def _run_script(source):
    # Isolate optional imports and limit worker startup time if a pool hangs.
    subprocess.run(
        [sys.executable, "-c", dedent(source)],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
        timeout=30,
    )


def test_serial_without_parallel_extra():
    _run_script("""
        import sys
        sys.modules["pathos"] = sys.modules["multiprocess"] = None
        from deluca.utils.experiment import experiment

        @experiment("x", [1, 2, 3])
        def square(x):
            return x * x

        assert square.run() == [1, 4, 9]
        try:
            square.run(processes=2)
        except ImportError as exc:
            assert ".[parallel]" in str(exc)
        else:
            raise AssertionError("Expected an installation hint for parallel experiments")
    """)


def test_parallel_workers_preserve_order():
    pytest.importorskip("pathos")
    _run_script("""
        import os
        import sys
        from deluca.utils.experiment import experiment

        @experiment("x", [3, 1, 4, 2])
        def square(x):
            import os
            return x * x, os.getpid()

        assert "pathos" not in sys.modules and "multiprocess" not in sys.modules
        for _ in range(2):
            results = square.run(processes=2, chunksize=2)
            assert [v for v, _ in results] == [9, 1, 16, 4]
            assert all(pid != os.getpid() for _, pid in results)
    """)
