"""Bounded local JSON transport shared by desktop and other owned services."""
import json,socket,time


def send_json_command(path,command,*,timeout=2.0):
    payload=json.dumps(dict(command),separators=(',',':')).encode()+b'\n'
    if len(payload)>128*1024:return {'ok':False,'error':'request budget'}
    budget=max(.1,min(float(timeout),10));deadline=time.monotonic()+budget
    client=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);client.settimeout(budget)
    try:
        client.connect(str(path));remaining=deadline-time.monotonic()
        if remaining<=0:raise TimeoutError('request deadline')
        client.settimeout(remaining);client.sendall(payload);response=b''
        while not response.endswith(b'\n') and len(response)<1024*1024:
            remaining=deadline-time.monotonic()
            if remaining<=0:raise TimeoutError('response deadline')
            client.settimeout(remaining);chunk=client.recv(min(65536,1024*1024+1-len(response)))
            if not chunk:break
            response+=chunk
    except OSError as exc:return {'ok':False,'error':str(exc)}
    finally:client.close()
    try:
        if not response.endswith(b'\n') or len(response)>1024*1024:return {'ok':False,'error':'incomplete or oversized response'}
        data=json.loads(response)
        return data if isinstance(data,dict) else {'ok':False,'error':'invalid response'}
    except (ValueError,UnicodeError):return {'ok':False,'error':'invalid response'}


def handle_json_connection(connection,dispatch):
    deadline=time.monotonic()+.5
    try:
        raw=bytearray()
        while not raw.endswith(b'\n'):
            remaining=deadline-time.monotonic()
            if remaining<=0:raise TimeoutError('request deadline')
            connection.settimeout(remaining);chunk=connection.recv(min(65536,128*1024+1-len(raw)))
            if not chunk:raise ValueError('incomplete request')
            raw.extend(chunk)
            if len(raw)>128*1024:raise ValueError('request budget')
        request=json.loads(raw);response=dispatch(request if isinstance(request,dict) else {})
        encoded=json.dumps(response,separators=(',',':')).encode()+b'\n'
        if len(encoded)>1024*1024:raise ValueError('response budget')
    except Exception as exc:encoded=json.dumps({'ok':False,'error':type(exc).__name__}).encode()+b'\n'
    try:connection.settimeout(.5);connection.sendall(encoded)
    except OSError:pass
