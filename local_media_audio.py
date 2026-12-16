"""An owned audio server with one virtual sink and no access to physical devices."""
from pathlib import Path
import os,shutil,signal,socket,subprocess,sys,tempfile,time

SINK='ina_media_private'
CONFIG='context.properties = { core.daemon = true core.name = ina-media support.dbus = false default.clock.rate = 48000 default.clock.quantum = 1024 }\ncontext.spa-libs = { audio.convert.* = audioconvert/libspa-audioconvert support.* = support/libspa-support }\ncontext.modules = [\n { name = libpipewire-module-protocol-native }\n { name = libpipewire-module-metadata }\n { name = libpipewire-module-spa-node-factory }\n { name = libpipewire-module-client-node }\n { name = libpipewire-module-adapter }\n { name = libpipewire-module-link-factory }\n { name = libpipewire-module-access args = { access.socket = { ina-media = unrestricted } } }\n { name = libpipewire-module-protocol-pulse }\n]\npulse.properties = { server.address = [ { address = "unix:native" client.access = unrestricted } ] }\nstream.properties = { adapter.auto-port-config = { mode = dsp } }\ncontext.objects = [\n { factory = spa-node-factory args = { factory.name = support.node.driver node.name = Dummy-Driver priority.driver = 20000 group = pipewire.dummy node.group = pipewire.dummy } }\n { factory = adapter args = { factory.name = support.null-audio-sink node.name = ina_media_private node.description = Ina_Private_Media media.class = Audio/Sink audio.position = [ FL FR ] adapter.auto-port-config = { mode = dsp monitor = true position = preserve } } }\n]\n'

class PrivateMediaAudio:
    def __init__(self):self.process=None;self.root=None

    def start(self):
        if self.process is not None and self.process.poll() is None:return self.root/'pulse/native'
        self.stop()
        root=Path(tempfile.mkdtemp(prefix='ina-media-audio-',dir='/tmp'));self.root=root
        config=root/'pipewire.conf';config.write_text(CONFIG);config.chmod(0o600)
        supervisor=root/'audio_supervisor.py'
        supervisor.write_bytes(Path(__file__).with_name('local_media_audio_supervisor.py').read_bytes());supervisor.chmod(0o600)
        args=['/usr/bin/bwrap','--unshare-all','--die-with-parent','--new-session',
            '--ro-bind','/usr','/usr','--symlink','usr/lib64','/lib64','--symlink','usr/lib','/lib','--symlink','usr/bin','/bin',
            '--dir','/etc','--ro-bind','/etc/ld.so.cache','/etc/ld.so.cache','--proc','/proc','--dev','/dev',
            '--size','67108864','--tmpfs','/tmp','--size','67108864','--tmpfs','/dev/shm',
            '--bind',str(root),'/runtime','--clearenv','--setenv','HOME','/tmp',
            '--setenv','XDG_RUNTIME_DIR','/runtime','--setenv','PIPEWIRE_RUNTIME_DIR','/runtime',
            '--setenv','PULSE_RUNTIME_PATH','/runtime/pulse','--setenv','PIPEWIRE_REMOTE','ina-media',
            '--setenv','OMP_NUM_THREADS','1','--setenv','MALLOC_ARENA_MAX','2',
            '/usr/bin/python3','-I','/runtime/audio_supervisor.py']
        worker=Path(__file__).with_name('local_media_worker.py')
        try:
            self.process=subprocess.Popen([sys.executable,'-I',str(worker),'900',*args],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
            deadline=time.monotonic()+3.0
            pulse=root/'pulse/native'
            while time.monotonic()<deadline:
                if self.process.poll() is not None:raise RuntimeError('private media audio failed')
                if pulse.exists():
                    try:
                        ready=subprocess.run(['/usr/bin/pactl','--server=unix:'+str(pulse),'get-default-sink'],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=.2)
                        if ready.returncode==0 and ready.stdout.strip()==SINK.encode():return pulse
                    except subprocess.TimeoutExpired:pass
            raise TimeoutError('private media audio startup deadline')
        except BaseException:self.stop();raise

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            try:os.killpg(self.process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            try:self.process.wait(timeout=.2)
            except subprocess.TimeoutExpired:return False
        self.process=None
        if self.root is not None:shutil.rmtree(self.root);self.root=None
        return True
