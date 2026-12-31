"""Process management helpers using psutil (avoid PowerShell quoting issues)."""
import sys
import time
import psutil


def kill_matching(patterns, exclude_substrings=()):
    victims = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        cmd = " ".join(p.info["cmdline"] or [])
        if any(pat in cmd for pat in patterns) and not any(ex in cmd for ex in exclude_substrings):
            victims.append(p)
    for p in victims:
        try:
            print("killing", p.pid, p.name(), "children:", len(p.children()))
            for c in p.children(recursive=True):
                try:
                    c.kill()
                except psutil.NoSuchProcess:
                    pass
            p.kill()
        except psutil.NoSuchProcess:
            pass
    time.sleep(2)
    return len(victims)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    if mode == "pilot":
        # Only python processes running orchestrator.py (never Strata's python.exe running serve scripts).
        for p in psutil.process_iter(["pid", "name", "cmdline"]):
            cmd = " ".join(p.info["cmdline"] or [])
            if "python" in (p.info["name"] or "").lower() and "orchestrator.py" in cmd and "manage_procs.py" not in cmd:
                print("killing pilot tree root", p.pid)
                for c in p.children(recursive=True):
                    try:
                        c.kill()
                    except psutil.NoSuchProcess:
                        pass
                try:
                    p.kill()
                except psutil.NoSuchProcess:
                    pass
        time.sleep(2)
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        cmd = " ".join(p.info["cmdline"] or [])
        if "python" in (p.info["name"] or "").lower():
            print(p.pid, cmd[:110])
