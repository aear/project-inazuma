"""Fixed children within one private audio PID/mount namespace; no hardware profile."""
import os,signal,subprocess,time

def main():
    core=subprocess.Popen(['/usr/bin/pipewire','-c','/runtime/pipewire.conf'])
    manager=None
    try:
        deadline=time.monotonic()+.5
        while not os.path.exists('/runtime/pulse/native'):
            if core.poll() is not None or time.monotonic()>deadline:raise RuntimeError('private audio core unavailable')
            time.sleep(.025)
        manager=subprocess.Popen(['/usr/bin/wireplumber','--profile','policy'])
        # Block until either fixed child exits. Namespace shutdown owns the other.
        os.wait()
    finally:
        for child in (manager,core):
            if child is not None and child.poll() is None:
                child.kill()
                try:child.wait(timeout=.2)
                except subprocess.TimeoutExpired:pass

if __name__=='__main__':main()
