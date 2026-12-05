"""Run a Python script with periodic stack dumps of all threads (no ptrace / py-spy / sudo needed).

On the GPU box ptrace is restricted, so py-spy cannot attach to a hung Isaac Sim process.
faulthandler runs inside the process instead: a watchdog thread writes every thread's Python
stack to a file every PYSTACK_EVERY seconds, even while the main thread is busy in C/C++.
`kill -USR1 <pid>` writes an extra dump immediately.

    PYSTACK_FILE=runs/pystack.log PYSTACK_EVERY=120 python scripts/pystack_run.py scripts/collect_data.py <args...>
"""
import faulthandler
import os
import runpy
import signal
import sys

every = int(os.environ.get("PYSTACK_EVERY", "120"))
out = open(os.environ.get("PYSTACK_FILE", "pystack.log"), "w", buffering=1)
out.write(f"[N0VTLA] pystack: pid={os.getpid()} every={every}s argv={sys.argv[1:]}\n")
faulthandler.enable(file=out, all_threads=True)          # crashes (segfault etc.)
faulthandler.dump_traceback_later(every, repeat=True, file=out)
faulthandler.register(signal.SIGUSR1, file=out, all_threads=True)

script = os.path.abspath(sys.argv[1])
sys.argv = sys.argv[1:]
sys.path[0] = os.path.dirname(script)  # as if started as `python <script>`
runpy.run_path(script, run_name="__main__")
