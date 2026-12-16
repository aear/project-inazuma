"""Local channel connection controls; Google credentials never appear in the GUI."""
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from pathlib import Path
import webbrowser,subprocess,threading
from runtime_environment import project_python
from youtube_policy import TERMS,PRIVACY,POLICY_VERSION


def open_youtube_setup(parent,*,child,project_root):
    root=Path(project_root);window=tk.Toplevel(parent);window.title('Ina — YouTube connection');window.geometry('760x580')
    frame=ttk.Frame(window,padding=16);frame.pack(fill='both',expand=True)
    ttk.Label(frame,text='Connect the channel using a Google Desktop OAuth client JSON.',wraplength=680).pack(anchor='w')
    path=tk.StringVar();row=ttk.Frame(frame);row.pack(fill='x',pady=12)
    ttk.Entry(row,textvariable=path).pack(side='left',fill='x',expand=True)
    # Metadata-only discovery: never parse the credential in the GUI.
    import stat,os
    secret_dir=root/'.secrets'
    try:
        candidates=[]
        for index,item in enumerate(secret_dir.iterdir()):
            if index>=32:break
            info=item.lstat()
            if item.suffix=='.json' and stat.S_ISREG(info.st_mode) and info.st_uid==os.getuid() and stat.S_IMODE(info.st_mode)==0o600 and info.st_nlink==1:candidates.append(item)
        if len(candidates)==1:path.set(str(candidates[0]))
    except OSError:pass
    def browse():
        selected=filedialog.askopenfilename(parent=window,title='Google Desktop OAuth client',filetypes=[('JSON','*.json')])
        if selected:path.set(selected)
    ttk.Button(row,text='Choose file',command=browse).pack(side='left',padx=6)
    text=('Uses YouTube API Services to read published comments on the authorised channel. Newer unanswered comments are offered first; Ina may defer or decline. '
        'Comment text stays in temporary working memory and is not automatically copied into long-term learning or the shared comms log. '
        'Private drafts and target references expire after seven days. Public replies appear as the channel and start with “Ina: ”. '
        'Only comment replies are supported: no uploads, likes, moderation or video downloads. '
        'Disconnect & clear revokes this connection and removes only its local inbox/drafts, without deleting public comments.')
    ttk.Label(frame,text=text,wraplength=680,justify='left').pack(anchor='w',pady=6)
    links=ttk.Frame(frame);links.pack(anchor='w',pady=6)
    ttk.Button(links,text='YouTube terms',command=lambda:webbrowser.open(TERMS)).pack(side='left')
    ttk.Button(links,text='Google privacy policy',command=lambda:webbrowser.open(PRIVACY)).pack(side='left',padx=6)
    accepted=tk.BooleanVar(value=False);allow=tk.BooleanVar(value=False)
    ttk.Checkbutton(frame,text='I accept YouTube’s terms and this local bridge privacy policy.',variable=accepted).pack(anchor='w',pady=5)
    ttk.Checkbutton(frame,text='Authorise Ina to choose and post public comment replies on this channel.',variable=allow).pack(anchor='w',pady=5)
    status=tk.StringVar(value='Enable YouTube Data API v3, create a Desktop OAuth client, then download its JSON.')
    ttk.Label(frame,textvariable=status,wraplength=680).pack(anchor='w',pady=10)
    def connect():
        if not accepted.get():messagebox.showinfo('Privacy acceptance','Read and accept the policy before connecting.',parent=window);return
        if not path.get():messagebox.showinfo('Client file','Choose the Google Desktop OAuth JSON file.',parent=window);return
        executable=project_python(root,service='youtube_bridge')
        command=[executable,str(root/'youtube_auth.py'),'--client-json',path.get(),'--child',child,'--accept-privacy']
        allow_requested=allow.get()
        button.configure(state='disabled');status.set('Complete Google’s authorisation in your browser. No public reply is sent by this connection step.')
        def work():
            try:
                result=subprocess.run(command,cwd=root,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=210)
                okay=result.returncode==0;connected=None
                if okay:
                    import json
                    connected=json.loads(result.stdout.decode().strip().splitlines()[-1])
            except (OSError,ValueError,IndexError,subprocess.TimeoutExpired):okay=False;connected=None
            def done():
                if not window.winfo_exists():return
                button.configure(state='normal')
                if not okay:
                    status.set('Connection incomplete. Check the client is Desktop type, API is enabled and Google consent was completed.');return
                status.set('Connected to '+connected['channel_title']+' ('+connected['channel_id']+'). Public replies are disabled.')
                if allow_requested and messagebox.askyesno('Approve the connected channel',
                    'Authorise Ina-chosen public replies on '+connected['channel_title']+'\n'+connected['channel_id']+'\nEach reply starts with Ina: .',parent=window):
                    def enable():
                        args=[executable,str(root/'youtube_auth.py'),'--child',child,'--enable-replies','--expected-channel-id',connected['channel_id']]
                        try:success=subprocess.run(args,cwd=root,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=30).returncode==0
                        except (OSError,subprocess.TimeoutExpired):success=False
                        try:window.after(0,lambda:status.set('Public replies authorised for '+connected['channel_title']+'. Start/restart the YouTube bridge when ready.' if success else 'Public reply approval failed; connection stays read-only.'))
                        except (RuntimeError,tk.TclError):pass
                    threading.Thread(target=enable,daemon=True,name='youtube-channel-approval').start()
            try:window.after(0,done)
            except (RuntimeError,tk.TclError):pass
        threading.Thread(target=work,daemon=True,name='youtube-connection').start()
    button=ttk.Button(frame,text='Connect Google account',command=connect);button.pack(anchor='w')
    def disconnect():
        if not messagebox.askyesno('Disconnect YouTube','Revoke this bridge’s Google access and clear its local drafts/cache? Public comments stay on YouTube. An in-flight reply may already have been posted.',parent=window):return
        status.set('Disconnecting; waiting for the bridge to release its files…')
        def work():
            try:
                command=[project_python(root,service='youtube_bridge'),str(root/'youtube_auth.py'),'--child',child,'--disconnect']
                result=subprocess.run(command,cwd=root,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=25)
                okay=result.returncode==0
            except (OSError,subprocess.TimeoutExpired):okay=False
            try:window.after(0,lambda:status.set('Disconnected; local bridge data cleared.' if okay else 'Disconnect incomplete; posting is paused. Review Google app permissions and retry after the bridge stops.'))
            except (RuntimeError,tk.TclError):pass
        threading.Thread(target=work,daemon=True,name='youtube-disconnect').start()
    ttk.Button(frame,text='Disconnect & clear local bridge data',command=disconnect).pack(anchor='w',pady=8)
    return window
