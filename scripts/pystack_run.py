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
if hasattr(faulthandler, "register"):  # not on Windows
    faulthandler.register(signal.SIGUSR1, file=out, all_threads=True)


# Diagnostic overrides for the target script's isaaclab SimulationContext (no edits in UniVTAC):
#   N0VTLA_SIM_DEVICE=cpu        -> SimulationCfg.device
#   N0VTLA_NO_CCD=1              -> SimulationCfg.physx.enable_ccd = False
#   N0VTLA_CARB="/a/b=false;/c=1" -> carb settings set right before SimulationContext is created
_dev = os.environ.get("N0VTLA_SIM_DEVICE", "")
_noccd = os.environ.get("N0VTLA_NO_CCD", "") == "1"
_carb = [kv for kv in os.environ.get("N0VTLA_CARB", "").split(";") if "=" in kv]


def _carb_value(s):
    if s.lower() in ("true", "false"):
        return s.lower() == "true"
    for t in (int, float):
        try:
            return t(s)
        except ValueError:
            pass
    return s


def _patch_sim_context(mod):
    sc = mod.SimulationContext
    orig = sc.__init__

    def __init__(self, cfg=None, *a, **k):
        if cfg is not None:
            if _dev:
                cfg.device = _dev
            if _noccd:
                cfg.physx.enable_ccd = False
            print(f"[N0VTLA] override SimulationCfg: device={cfg.device} enable_ccd={cfg.physx.enable_ccd}", flush=True)
        if _carb:
            import carb
            st = carb.settings.get_settings()
            for kv in _carb:
                key, val = kv.split("=", 1)
                st.set(key.strip(), _carb_value(val.strip()))
                print(f"[N0VTLA] override carb {key.strip()} = {st.get(key.strip())!r}", flush=True)
        orig(self, cfg, *a, **k)

    sc.__init__ = __init__


if _dev or _noccd or _carb:
    import importlib.abc

    class _Hook(importlib.abc.MetaPathFinder):
        target = "isaaclab.sim.simulation_context"

        def find_spec(self, name, path, target=None):
            if name != self.target:
                return None
            for f in sys.meta_path:
                if f is self or not hasattr(f, "find_spec"):
                    continue
                spec = f.find_spec(name, path, target)
                if spec is not None:
                    break
            else:
                return None
            exec_orig = spec.loader.exec_module

            def exec_module(module):
                exec_orig(module)
                _patch_sim_context(module)
                sys.meta_path.remove(self)

            spec.loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Hook())
    out.write(f"[N0VTLA] sim overrides armed: device={_dev or '-'} no_ccd={_noccd} carb={_carb}\n")

script = os.path.abspath(sys.argv[1])
sys.argv = sys.argv[1:]
sys.path[0] = os.path.dirname(script)  # as if started as `python <script>`
runpy.run_path(script, run_name="__main__")
