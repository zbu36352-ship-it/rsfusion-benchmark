"""One-time WHU queue switch at an epoch checkpoint; run manually in WSL."""
import argparse,json,os,signal,subprocess,sys,time
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/whu_seed100_extra6_mrfs_attnfp32_pilot1_full100_20261103_213809_210679'
RUNNER=ROOT/'tools/run_whu_extra6_mrfs_fp32_cf_last_serial.py'
ORDER=['mrfs','miefnet','asd','ddhrnet','dcifnet','cfformer']

def processes():
    rows=subprocess.check_output(['ps','-eo','pid=,ppid=,args='],text=True)
    result={}
    for row in rows.splitlines():
        parts=row.strip().split(None,2)
        if len(parts)==3:result[int(parts[0])]=(int(parts[1]),parts[2])
    return result

def active(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except FileNotFoundError:return False

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    import fcntl
    switch_lock=(ROOT/'runs/.whu_cf_last_switch.lock').open('a+')
    fcntl.flock(switch_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=json.loads((RUN/'progress.json').read_text())
    table=processes()
    targets=[]
    for pid,(ppid,cmd) in table.items():
        try:
            words=[w.decode(errors='replace') for w in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0') if w]
        except (FileNotFoundError,PermissionError):continue
        if not words or not Path(words[0]).name.startswith('python') or '--plan' in words:continue
        if any(Path(w).name=='run_whu_extra6_mrfs_fp32_serial.py' for w in words):targets.append(pid)
        if any(Path(w).name==RUNNER.name for w in words):raise RuntimeError('Reordered runner is already running; do not launch twice')
    assert len(targets)<=1,'Multiple original runners found'
    pid=targets[0] if targets else None
    checkpoint=RUN/'full'/state['method']/'last.pt'
    assert checkpoint.is_file(),'No full-training epoch checkpoint; do not interrupt this phase'
    sys.path.insert(0,str(ROOT))
    from rsbench_innovation import runtime
    locks=json.loads((checkpoint.parent/'locks.json').read_text())
    assert locks['source']['sha256']==runtime.source_lock()['sha256'],'Source changed; refusing to switch'
    print('Run:',RUN,flush=True)
    print('Current method:',state['method'],'runner PID:',pid,flush=True)
    print('New order:',' -> '.join(ORDER),flush=True)
    print('Hyperparameters and precision unchanged.',flush=True)
    if args.check:return
    audit=ROOT/'work'/('whu_cf_last_switch_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    audit.mkdir(parents=True)
    (audit/'progress_before.json').write_text(json.dumps(state,indent=2))
    if pid and active(pid):
        initial=checkpoint.stat().st_mtime_ns
        print('Waiting for the next epoch checkpoint before switching...',flush=True)
        deadline=time.monotonic()+3600
        while active(pid) and checkpoint.stat().st_mtime_ns==initial:
            if time.monotonic()>deadline:raise TimeoutError('No checkpoint in one hour; original training was left running')
            time.sleep(.2)
        if active(pid):
            os.kill(pid,signal.SIGSTOP)
            stopped=[pid]
            try:
                for _ in range(3):
                    table=processes();tree={pid}
                    while True:
                        added={p for p,(parent,_) in table.items() if parent in tree}
                        if added<=tree:break
                        tree|=added
                    for child in tree:
                        if child not in stopped and active(child):
                            os.kill(child,signal.SIGSTOP);stopped.append(child)
                (audit/'stopped_pids.json').write_text(json.dumps(stopped))
            except BaseException:
                for child in stopped:
                    if active(child):os.kill(child,signal.SIGCONT)
                raise
            for child in reversed(stopped):
                if active(child):
                    os.kill(child,signal.SIGTERM);os.kill(child,signal.SIGCONT)
            deadline=time.monotonic()+20
            while any(active(child) for child in stopped):
                if time.monotonic()>deadline:raise RuntimeError('Some original processes remain; no new runner launched')
                time.sleep(.2)
    # Preserve any interrupted phase that has no recoverable checkpoint.
    moved=[]
    for phase in ('pilot','full'):
        for name in ORDER:
            d=RUN/phase/(name+'_r18_fpn64')
            if d.is_dir() and not (d/'last.pt').exists() and not (d/'receipt.json').exists():
                dest=audit/phase/d.name;dest.parent.mkdir(parents=True,exist_ok=True)
                d.rename(dest);moved.append({'old':str(d),'backup':str(dest)})
    # Shared lock must now be free; do not overlap another queue.
    import fcntl
    with (ROOT/'runs/.potsdam_seed100_serial.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(lock,fcntl.LOCK_UN)
    log=ROOT/'whu_extra6_mrfs_fp32_cf_last.log'
    with log.open('a') as stream:
        stream.write('\nQUEUE_SWITCH '+datetime.now().isoformat()+'\n');stream.flush()
        proc=subprocess.Popen([str(ROOT/'.venv/bin/python'),'-B','-u',str(RUNNER),'--resume-run',str(RUN)],
            cwd=ROOT,env={**os.environ,'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'},
            stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    record={'run':str(RUN),'order':ORDER,'new_pid':proc.pid,'log':str(log),'moved_unrecoverable_phases':moved,'config_changed':False,'precision_changed':False}
    (audit/'switch.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2),flush=True)

if __name__=='__main__':main()
