"""Window flags for background media subprocesses on Windows."""
import os
import subprocess


def quiet_process_options():
    return {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
