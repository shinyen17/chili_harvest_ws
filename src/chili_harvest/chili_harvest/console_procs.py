"""Starts and stops the robot's programs (camera, MoveIt, perception, controller)
for the web console. No ROS imports, so it can be tested on any PC."""
import os
import signal
import subprocess
import threading
import time


class ManagedProcess:
    def __init__(self, name, log_dir):
        self.name = name
        self.log_path = os.path.join(log_dir, f'{name}.log')
        self.proc = None
        self.cmd = None
        self.started = None
        self.stopped_by_user = False
        self.lock = threading.Lock()

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, cmd):
        with self.lock:
            if self.running():
                return False, f'{self.name} is already running'
            self.cmd = list(cmd)
            log = open(self.log_path, 'w', buffering=1)
            log.write(f'$ {" ".join(self.cmd)}\n')
            self.proc = subprocess.Popen(self.cmd, stdout=log, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, start_new_session=True)
            self.started = time.time()
            self.stopped_by_user = False
            return True, f'Started {self.name}'

    def stop(self, timeout=8.0):
        with self.lock:
            self.stopped_by_user = True
            if not self.running():
                return True, f'{self.name} is not running'
            pgid = os.getpgid(self.proc.pid)
            for sig, wait in ((signal.SIGINT, timeout), (signal.SIGTERM, 3.0),
                              (signal.SIGKILL, 2.0)):
                try:
                    os.killpg(pgid, sig)
                except ProcessLookupError:
                    break
                try:
                    self.proc.wait(wait)
                    break
                except subprocess.TimeoutExpired:
                    continue
            return True, f'Stopped {self.name}'

    def died(self):
        """Started by the console, ended by itself (not by Stop)."""
        return self.proc is not None and self.proc.poll() is not None and not self.stopped_by_user

    def status(self):
        if self.proc is None:
            return {'managed': False, 'running': False}
        code = self.proc.poll()
        return {'managed': True, 'running': code is None, 'exit_code': code,
                'uptime': round(time.time() - self.started) if code is None else None,
                'cmd': ' '.join(self.cmd)}

    def tail(self, n=150):
        try:
            with open(self.log_path, 'rb') as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                f.seek(max(0, size - 64 * 1024))
                lines = f.read().decode('utf-8', 'replace').splitlines()
            return lines[-n:]
        except FileNotFoundError:
            return []

    def log_contains(self, patterns):
        text = '\n'.join(self.tail(400))
        return next((p for p in patterns if p in text), None)


class ProcessManager:
    NAMES = ('camera', 'robot', 'perception', 'controller')

    def __init__(self, log_dir):
        os.makedirs(log_dir, exist_ok=True)
        self.procs = {n: ManagedProcess(n, log_dir) for n in self.NAMES}

    def __getitem__(self, name):
        return self.procs[name]

    def stop_all(self):
        # reverse order: controller first, camera last
        for n in reversed(self.NAMES):
            self.procs[n].stop()
