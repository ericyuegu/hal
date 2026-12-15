"""Start the Windows practice window, a cancellable game worker or the offline release check."""

import multiprocessing
import os
import sys

if __name__ == "__main__":
    with open(os.devnull, "w") as sink:
        if sys.stdout is None:
            sys.stdout = sink
        if sys.stderr is None:
            sys.stderr = sink
        multiprocessing.freeze_support()
        from window import main

        main()
