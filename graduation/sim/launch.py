"""Isaac Sim / Omniverse `SimulationApp` lifecycle wrapper with guaranteed teardown on exception.

--- [教学导读] ---
Isaac Lab 必须在 `import torch` / `import omni.*` 绝大多数仿真模块之前先启动 `AppLauncher(args).app`，并在退出时调用 `app.close()` 释放 GPU 上下文。
"""

import sys
import traceback


def launch(launcher, args, run):
    """Run a workflow after Isaac has started and close it on exit."""
    app = launcher(args).app
    try:
        run(args)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        app.close()
