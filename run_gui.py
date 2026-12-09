"""Start the application:   python run_gui.py

The guard below is required: the engine process and the Dask workers are started with
multiprocessing "spawn", which imports this file again in every child."""
import multiprocessing
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

if __name__ == "__main__":
    multiprocessing.freeze_support()
    from gui.app import main
    main()
