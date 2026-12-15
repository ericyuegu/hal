"""Start the Windows practice window, a cancellable game worker or the offline release check."""

import multiprocessing
import os
import sys
import traceback
from pathlib import Path

if __name__ == "__main__":
    with open(os.devnull, "w") as sink:
        if sys.stdout is None:
            sys.stdout = sink
        if sys.stderr is None:
            sys.stderr = sink
        multiprocessing.freeze_support()
        if sys.platform == "linux" and sys.argv[1:3] == ["-m", "hal.sim.pdeathsig_exec"]:
            from hal.sim.pdeathsig_exec import main as exec_dolphin

            del sys.argv[1:3]
            os.environ["LD_LIBRARY_PATH"] = os.environ.pop("LD_LIBRARY_PATH_ORIG", "")
            exec_dolphin()
        try:
            from window import main
        except Exception:
            if len(sys.argv) == 3 and sys.argv[1] == "--check":
                Path(sys.argv[2]).write_text(traceback.format_exc())
                raise SystemExit(1) from None
            raise

        main()
