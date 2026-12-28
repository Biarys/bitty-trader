"""
The system's window to choose a folder, for the page's Browse button. A browser never tells a page
the path of a chosen folder, but the server runs on the user's own computer and can ask itself.

The window gets a process of its own: tkinter must run on a main thread, and requests don't.
"""
import json
import os
import subprocess
import sys


def choose_folder(start):
    """Opens the window in the folder start and waits. Returns the chosen path, or None if it was
    cancelled. Raises RuntimeError if there is no window to open, as on a server without a screen."""
    # -P: this file's folder must not hide modules that tkinter imports
    done = subprocess.run([sys.executable, "-P", os.path.abspath(__file__), os.path.abspath(start)],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(done.stderr.strip().splitlines()[-1] if done.stderr.strip() else f"code {done.returncode}")
    path = json.loads(done.stdout)
    return os.path.normpath(path) if path else None


def _main():
    import tkinter
    from tkinter import filedialog
    root = tkinter.Tk()
    root.withdraw()
    # or it opens behind the browser
    root.attributes("-topmost", True)
    path = filedialog.askdirectory(parent=root, initialdir=sys.argv[1], mustexist=True, title="Folder with a CSV per stock")
    print(json.dumps(path or None))


if __name__ == "__main__":
    _main()
