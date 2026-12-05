"""One bounded X11 helper per consumer; native display hangs stay outside cognition/UI.

Only fixed display operations cross this pipe. No shell, host commands, journals,
key text or pixels are retained as diagnostic history. No input is replayed.
"""
from __future__ import annotations
import json,os,re,select,struct,subprocess,sys,threading,time
from pathlib import Path
from types import SimpleNamespace
from ina_ml import RGBFrame

MAX_PIXELS=4096*2160
MAX_META=64*1024
MAX_REQUEST=128*1024
MAX_FRAME=MAX_PIXELS*3
_QUARANTINED=[]


class DisplayUnavailable(RuntimeError):pass


class BoundedDesktop:
    def __init__(self,display,*,timeout=1.0):
        if not isinstance(display,str) or not re.fullmatch(r':[1-9][0-9]{0,3}(?:\.0)?',display):raise ValueError('local virtual display required')
        if not .05<=timeout<=3:raise ValueError('display operation timeout')
        self.display_name=display;self.timeout=timeout;self.process=None;self._lock=threading.RLock()
        self._pressed_keys=set();self._pressed_buttons=set()
        self.last_health={'status':'not_probed','completed_operations':0}
        self._start()
        try:self.size()
        except Exception:self.close();raise

    def _start(self):
        for p in list(_QUARANTINED):
            if p.poll() is not None:
                p.stdin.close();p.stdout.close();_QUARANTINED.remove(p)
        if _QUARANTINED:raise DisplayUnavailable('previous helper still waiting for kernel I/O')
        if self.process is not None:
            if self.process.poll() is None:raise DisplayUnavailable('previous display helper has not exited')
            self.process=None
        env=dict(os.environ)
        for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[key]='1'
        self.process=subprocess.Popen([sys.executable,'-u','-m','ina_desktop.worker',self.display_name],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,env=env)
        os.set_blocking(self.process.stdin.fileno(),False);os.set_blocking(self.process.stdout.fileno(),False)

    def _transfer(self,data=None,*,size=0,deadline):
        out=bytearray();offset=0
        fd=(self.process.stdin if data is not None else self.process.stdout).fileno()
        while offset<(len(data) if data is not None else size):
            remaining=deadline-time.monotonic()
            if remaining<=0:raise TimeoutError('display helper deadline')
            readable,writable,_=select.select([] if data is not None else [fd],[fd] if data is not None else [],[],remaining)
            if not readable and not writable:raise TimeoutError('display helper deadline')
            try:
                if data is not None:offset+=os.write(fd,data[offset:])
                else:
                    chunk=os.read(fd,min(65536,size-offset))
                    if not chunk:raise EOFError('display helper disconnected')
                    out.extend(chunk);offset+=len(chunk)
            except BlockingIOError:continue
        return bytes(out)

    def request(self,action,**arguments):
        with self._lock:
            if self.process is None or self.process.poll() is not None:raise DisplayUnavailable('display helper is offline; reconnect required')
            raw=json.dumps({'action':action,**arguments},separators=(',',':')).encode()+b'\n'
            if len(raw)>MAX_REQUEST:raise ValueError('display request budget')
            started=time.monotonic();deadline=started+self.timeout
            try:
                self._transfer(raw,deadline=deadline)
                length=struct.unpack('!I',self._transfer(size=4,deadline=deadline))[0]
                if length>MAX_META:raise ValueError('display metadata budget')
                result=json.loads(self._transfer(size=length,deadline=deadline))
                if not isinstance(result,dict):raise ValueError('display response shape')
                n=result.get('payload_bytes',0)
                if type(n) is not int or not 0<=n<=MAX_FRAME:raise ValueError('display frame budget')
                payload=self._transfer(size=n,deadline=deadline) if n else b''
            except (OSError,TimeoutError,EOFError,ValueError) as exc:
                self.last_health={'status':'unavailable','error_type':type(exc).__name__,'action':action,'elapsed_ms':round((time.monotonic()-started)*1000,3),'completed_operations':self.last_health.get('completed_operations',0)}
                self.close();raise DisplayUnavailable('display helper unavailable; action was not retried') from exc
            self.last_health={'status':'responsive','action':action,'elapsed_ms':round((time.monotonic()-started)*1000,3),'completed_operations':self.last_health.get('completed_operations',0)+1,'application_responsiveness':'not_assessed'}
            if not result.get('ok'):raise ValueError(result.get('error','display operation rejected'))
            return result,payload

    def size(self):
        value,_=self.request('size');return tuple(value['size'])

    def capture(self,*,max_width=None,max_height=None):
        value,payload=self.request('capture',max_width=max_width,max_height=max_height);w,h=value['size']
        self.source_size=tuple(value.get('source_size') or value['size'])
        if type(w) is not int or type(h) is not int or not 0<w*h<=MAX_PIXELS or len(payload)!=w*h*3:raise DisplayUnavailable('invalid display frame')
        return RGBFrame(w,h,payload)

    def windows(self):return [SimpleNamespace(**v) for v in self.request('windows')[0]['windows']]
    def tile(self):return self.request('tile')[0]['windows']
    def focus_tool(self,name):
        value=self.request('focus_tool',name=name)[0].get('window');return SimpleNamespace(**value) if value else None
    def cycle_window(self,direction=1):
        value=self.request('cycle_window',direction=direction)[0].get('window');return SimpleNamespace(**value) if value else None
    def focus(self,window_id):self.request('focus',window_id=window_id)
    def mouse_move(self,x,y):self.request('mouse_move',x=x,y=y)
    def mouse_button(self,button,pressed):
        if pressed:self._pressed_buttons.add(button)
        self.request('mouse_button',button=button,pressed=pressed)
        if not pressed:self._pressed_buttons.discard(button)
    def key(self,keysym,pressed):
        if pressed:self._pressed_keys.add(keysym)
        self.request('key',keysym=keysym,pressed=pressed)
        if not pressed:self._pressed_keys.discard(keysym)
    def type_text(self,text):self.request('type_text',text=text)
    def release_inputs(self):
        self.request('release_inputs')
        self._pressed_keys.clear();self._pressed_buttons.clear()
    def save_ppm(self,path):
        frame=self.capture();path=Path(path);path.write_bytes(frame.ppm());return path
    def close(self):
        with self._lock:
            p=self.process
            if p is None:return
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=.1)
                except subprocess.TimeoutExpired:
                    p.kill()
                    try:p.wait(timeout=.1)
                    except subprocess.TimeoutExpired:pass
            if p.poll() is not None:
                p.stdin.close();p.stdout.close();self.process=None
            elif p not in _QUARANTINED:_QUARANTINED.append(p)


def main():
    # Linux parent-death signalling also covers a viewer/service killed before
    # its normal close path; never leave a display helper detached by design.
    import ctypes,signal
    parent=os.getppid()
    libc=ctypes.CDLL(None,use_errno=True)
    libc.prctl.argtypes=[ctypes.c_int,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_ulong]
    libc.prctl.restype=ctypes.c_int
    if libc.prctl(1,signal.SIGTERM,0,0,0)!=0 or parent<=1 or os.getppid()!=parent:
        return
    from .x11 import X11Desktop
    desktop=X11Desktop(sys.argv[1])
    try:
        while True:
            raw=sys.stdin.buffer.readline(MAX_REQUEST+1)
            if not raw:return
            if len(raw)>MAX_REQUEST:return
            response={'ok':True};payload=b''
            try:
                value=json.loads(raw);action=value['action']
                if action=='size':response['size']=desktop.size()
                elif action=='capture':
                    w,h=desktop.size()
                    if not 0<w*h<=MAX_PIXELS:raise ValueError('display pixel budget')
                    frame=desktop._capture_rgb();response['source_size']=[w,h]
                    mw,mh=value.get('max_width'),value.get('max_height')
                    if mw is not None or mh is not None:
                        if type(mw) is not int or type(mh) is not int or not 1<=mw<=4096 or not 1<=mh<=2160:raise ValueError('preview size budget')
                        from PIL import Image
                        image=Image.frombytes('RGB',(w,h),frame.data);image.thumbnail((mw,mh),Image.Resampling.BILINEAR)
                        frame=RGBFrame(image.width,image.height,image.tobytes())
                    response['size']=[frame.width,frame.height];payload=frame.data
                elif action=='windows':response['windows']=[v.__dict__ for v in desktop.windows()[:128]]
                elif action=='tile':response['windows']=desktop.tile()[:128]
                elif action=='focus_tool':
                    win=desktop.focus_tool(value['name']);response['window']=win.__dict__ if win else None
                elif action=='cycle_window':
                    win=desktop.cycle_window(value['direction']);response['window']=win.__dict__ if win else None
                elif action=='focus':desktop.focus(value['window_id'])
                elif action=='mouse_move':desktop.mouse_move(value['x'],value['y'])
                elif action=='mouse_button':desktop.mouse_button(value['button'],value['pressed'])
                elif action=='key':desktop.key(value['keysym'],value['pressed'])
                elif action=='type_text':
                    if not isinstance(value['text'],str) or len(value['text'])>16384:raise ValueError('text budget')
                    desktop.type_text(value['text'])
                elif action=='release_inputs':desktop.release_inputs()
                else:raise ValueError('unknown display operation')
            except Exception as exc:response={'ok':False,'error':type(exc).__name__};payload=b''
            response['payload_bytes']=len(payload);meta=json.dumps(response,separators=(',',':')).encode()
            if len(meta)>MAX_META:meta=b'{"ok":false,"error":"metadata budget","payload_bytes":0}';payload=b''
            sys.stdout.buffer.write(struct.pack('!I',len(meta))+meta+payload);sys.stdout.buffer.flush()
    finally:desktop.close()

if __name__=='__main__':main()
