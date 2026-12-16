"""Finite local playback on Ina's display and isolated virtual audio server, owned by its service.

The decoder gets a read-only file descriptor, not the library or live state.
No shell, URL fetching, playlists, autoplay queue or host desktop/audio fallback.
"""
from __future__ import annotations
import os,re,signal,stat,subprocess,sys,threading,uuid
from pathlib import Path,PurePosixPath
from ina_desktop.files import VirtualFileSystem,configured_drives
from local_media_audio import PrivateMediaAudio,SINK as INPUT_SINK

MAX_FILE_BYTES=2*1024**3


def open_media(fs,relative):
    if type(relative) is not str or not 1<=len(relative)<=2048 or '\\' in relative or '\x00' in relative:
        raise ValueError('select one relative local media path')
    parts=relative.split('/')
    if PurePosixPath(relative).is_absolute() or any(p in {'','.','..'} for p in parts):raise ValueError('relative path components required')
    suffix=Path(relative).suffix.lower()
    if suffix not in {'.mp4','.wav'}:raise ValueError('only local MP4/WAV playback')
    root=fs._drive('music').root
    fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:
        for part in parts[:-1]:
            nxt=os.open(part,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=fd)
            os.close(fd);fd=nxt
        media=os.open(parts[-1],os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=fd)
    finally:os.close(fd)
    try:
        info=os.fstat(media)
        if not stat.S_ISREG(info.st_mode) or not 12<=info.st_size<=MAX_FILE_BYTES:raise ValueError('regular media file exceeds byte bounds or is empty')
        header=os.pread(media,12,0)
        if suffix=='.wav' and not (header[:4] in {b'RIFF',b'RF64'} and header[8:12]==b'WAVE'):raise ValueError('WAV header required')
        if suffix=='.mp4' and header[4:8]!=b'ftyp':raise ValueError('MP4 header required')
        return media,suffix,{'size_bytes':info.st_size,'device':info.st_dev,'inode':info.st_ino,'mtime_ns':info.st_mtime_ns}
    except BaseException:os.close(media);raise


def _interval(seconds,start):
    if type(seconds) is not int or not 1<=seconds<=900 or type(start) is not int or not 0<=start<=86400:raise ValueError('bounded playback interval required')


def decoder_command(fd,suffix,*,display,pulse_socket,seconds,start=0):
    if not re.fullmatch(r':[1-9][0-9]{0,3}(?:\.0)?',display or ''):raise ValueError('own virtual display required')
    _interval(seconds,start)
    if suffix not in {'.wav','.mp4'}:raise ValueError('unsupported playback suffix')
    x=Path('/tmp/.X11-unix')/('X'+display[1:].split('.')[0])
    pulse=Path(pulse_socket)
    for path in (x,pulse):
        info=path.lstat()
        if not stat.S_ISSOCK(info.st_mode):raise ValueError('local display/audio socket unavailable')
    if pulse.lstat().st_uid!=os.getuid():raise PermissionError('private audio socket must belong to current user')
    target='/media/selected'+suffix
    args=['/usr/bin/bwrap','--unshare-all','--die-with-parent','--new-session',
        '--ro-bind','/usr','/usr','--symlink','usr/lib64','/lib64','--symlink','usr/lib','/lib',
        '--symlink','usr/bin','/bin','--dir','/etc','--ro-bind','/etc/ld.so.cache','/etc/ld.so.cache',
        '--proc','/proc','--dev','/dev','--size','67108864','--tmpfs','/tmp','--size','67108864','--tmpfs','/dev/shm','--dir','/media',
        '--ro-bind-fd',str(fd),target,'--dir','/tmp/.X11-unix','--ro-bind',str(x),str(x),
        '--ro-bind',str(pulse),'/tmp/pulse-native','--clearenv','--setenv','HOME','/tmp',
        '--setenv','DISPLAY',display,'--setenv','PULSE_SERVER','unix:/tmp/pulse-native',
        '--setenv','PULSE_SINK',INPUT_SINK,'--setenv','SDL_AUDIODRIVER','pulseaudio',
        '--setenv','SDL_VIDEODRIVER','x11','--setenv','SDL_RENDER_DRIVER','software',
        '--setenv','LIBGL_ALWAYS_SOFTWARE','1','--setenv','LP_NUM_THREADS','1','--setenv','OMP_NUM_THREADS','1',
        '--setenv','OPENBLAS_NUM_THREADS','1','--setenv','MALLOC_ARENA_MAX','2',
        '/usr/bin/ffplay','-hide_banner','-loglevel','error','-nostats','-autoexit',
        '-cpucount','1','-threads','1','-filter_threads','1','-max_alloc','67108864',
        '-protocol_whitelist','file','-format_whitelist','mov,wav',
        '-probesize','1048576','-analyzeduration','1000000',
        '-ss',str(start),'-t',str(seconds),'-volume','70','-window_title','Ina — chosen local media',
        '-x','960','-y','540','-i',target]
    return args


class LocalMediaPlayer:
    def __init__(self):
        self.process=None;self.timer=None;self.generation=None;self.selection=None
        self._lock=threading.RLock();self.last_reason='not_started';self.audio=PrivateMediaAudio();self.decoder_error=None
        self.pending=False;self.cancelled=False

    def status(self):
        with self._lock:
            code=self.process.poll() if self.process is not None else None
            active=self.process is not None and code is None
            state=('cancel_pending' if self.cancelled else 'preparing') if self.pending else ('process_running' if active else (('decoder_failed' if code else 'decoder_exited') if self.process is not None else self.last_reason))
            return {'schema':'ina.local_media_playback/V1','active':active,'pending':self.pending,'state':state,
                'exit_code':code,'selection':self.selection,'generation':self.generation,
                'decoder_error':self.decoder_error,'decoder_messages_authority':'none',
                'perception_confirmed':False,'audio_route':INPUT_SINK,'audio_monitor':INPUT_SINK+'.monitor',
                'network_access':False,'automatic_continuation':False,
                'audio_socket':str(self.audio.root/'pulse/native') if self.audio.root is not None else None}

    def _reserve(self,path,seconds,start):
        _interval(seconds,start)
        if type(path) is not str or not 1<=len(path)<=2048:raise ValueError('bounded media selection required')
        with self._lock:
            if self.pending or self.status()['active'] or self.last_reason=='stop_pending':raise ValueError('one player/job already active; stop or wait before choosing another')
            if self.timer is not None:self.timer.cancel();self.timer=None
            self.pending=True;self.cancelled=False;self.generation=uuid.uuid4().hex;self.decoder_error=None
            self.selection={'drive':'music','path':path,'start_seconds':start,'max_seconds':seconds}
            return self.generation

    def request_play(self,fs,path,*,display,seconds=300,start=0):
        token=self._reserve(path,seconds,start)
        thread=threading.Thread(target=self._attempt,args=(token,fs,path,display,seconds,start,False),daemon=True,name='ina-media-owner')
        thread.start()
        return self.status()

    def play(self,fs,path,*,display,seconds=300,start=0):
        # Synchronous component entry point for explicitly isolated tests/callers.
        token=self._reserve(path,seconds,start)
        self._attempt(token,fs,path,display,seconds,start,True)
        return self.status()

    def _cancelled(self,token):
        with self._lock:return self.generation!=token or self.cancelled

    @staticmethod
    def _kill(process):
        if process is not None and process.poll() is None:
            try:os.killpg(process.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            try:process.wait(timeout=.2)
            except subprocess.TimeoutExpired:return False
        return True

    def _attempt(self,token,fs,path,display,seconds,start,reraise):
        fd=None;gate_read=None;gate_write=None;process=None;admitted=False
        try:
            for executable in ('bwrap','ffplay','pipewire','wireplumber','python3','pactl'):
                if not Path('/usr/bin',executable).is_file():raise FileNotFoundError('local playback prerequisite unavailable: '+executable)
            # HDD I/O and process startup never hold the control/status lock.
            if callable(fs):fs=fs()
            fd,suffix,identity=open_media(fs,path)
            if self._cancelled(token):return
            args=decoder_command(fd,suffix,display=display,pulse_socket=self.audio.start(),seconds=seconds,start=start)
            if self._cancelled(token):return
            gate_read,gate_write=os.pipe()
            worker=Path(__file__).with_name('local_media_worker.py')
            process=subprocess.Popen([sys.executable,'-I',str(worker),'--gate',str(gate_read),str(seconds),*args],pass_fds=(fd,gate_read),
                stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,start_new_session=True)
            with self._lock:
                if not self._cancelled(token):
                    self.process=process;self.pending=False;self.selection['file_identity']=identity
                    if getattr(process,'stderr',None) is not None:
                        threading.Thread(target=self._read_error,args=(process.stderr,token),daemon=True,name='ina-media-diagnostic').start()
                    # A cancelled late-starting job receives EOF, never a play grant.
                    os.write(gate_write,b'1');admitted=True
                    self.timer=threading.Timer(seconds+5,self.stop,kwargs={'generation':token,'reason':'time_limit'})
                    self.timer.daemon=True;self.timer.start()
            if admitted and not reraise:
                # Linux parent-death is tied to the launching thread. Keep this
                # owner alive without polling until its finite decoder exits.
                process.wait()
        except BaseException as exc:
            with self._lock:
                if self.generation==token:
                    self.last_reason='preparation_failed';self.decoder_error={'text':str(exc)[:8192],'truncated':False,'instruction_authority':'none'}
            if reraise:raise
        finally:
            for descriptor in (fd,gate_read,gate_write):
                if descriptor is not None:os.close(descriptor)
            if not admitted:
                self._kill(process);self.audio.stop()
                with self._lock:
                    if self.generation==token:
                        self.pending=False
                        if self.cancelled:self.last_reason='cancelled'

    def _read_error(self,stream,generation):
        # One finite blocking read, no polling or persistent trace. Close at budget.
        try:
            with stream:raw=stream.read(8193)
        except OSError:raw=b''
        with self._lock:
            if generation==self.generation and raw:
                self.decoder_error={'text':raw[:8192].decode('utf-8',errors='replace'),'truncated':len(raw)>8192,'instruction_authority':'none'}

    def stop(self,*,generation=None,reason='stopped'):
        with self._lock:
            if generation is not None and generation!=self.generation:return self.status()
            if self.timer is not None:self.timer.cancel();self.timer=None
            self.cancelled=True
            # One pending job remains reserved until its I/O returns. No extra
            # preparation thread is spawned, and no cancelled decoder is granted.
            if self.pending:return {**self.status(),'stopped':False,'cancel_requested':True}
            process=self.process
            self.pending=True # Reserve cleanup while native child termination runs.
        killed=self._kill(process)
        audio_stopped=self.audio.stop() if killed else False
        with self._lock:
            self.pending=False
            if not killed or not audio_stopped:
                self.last_reason='stop_pending'
                return {**self.status(),'state':'stop_pending','stopped':False}
            self.process=None;self.last_reason=reason
            return {**self.status(),'stopped':True}
