"""Continue the verified completed-Concat queue without attaching logs to a TTY."""
import argparse,datetime,fcntl,json,os,signal,subprocess,sys
from pathlib import Path
from zoneinfo import ZoneInfo
ROOT=Path('/root/projects/rsfusion-benchmark')
BATCH=ROOT/'runs/innovation/seed100_20261022_133522_27594'
STATE=ROOT/'runs/innovation/seed100_remaining_state.json'
OLD_PARENT=27594
OLD_PYTHON=27666
OLD_TEE=27667

def cmdline(pid):
    try:return (Path('/proc')/str(pid)/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
    except FileNotFoundError:return ''
def active_training():
    found={}
    for p in Path('/proc').iterdir():
        if p.name.isdigit():
            command=cmdline(p.name)
            if 'tools/innovation_benchmark.py --train' in command:found[int(p.name)]=command
    return found
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    with (ROOT/'runs/innovation/.seed100_continue.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if STATE.exists():
            state=json.loads(STATE.read_text())
            command=cmdline(state['pid'])
            if 'run_innovation_seed100.sh' in command:
                print('Remaining queue already running. PID:',state['pid'])
                print('Log:',state['log'])
                return
            raise SystemExit('A continuation has already been launched; inspect its log/checkpoints before another launch: '+str(STATE))
        receipt_path=BATCH/'concat_r18_fpn64/full/receipt.json'
        receipt=json.loads(receipt_path.read_text())
        if not (receipt.get('status')=='COMPLETED' and receipt.get('epochs_completed')==100
                and receipt.get('identity',{}).get('method')=='concat_r18_fpn64'
                and receipt.get('seeds')==[100] and receipt.get('test') is not None):
            raise SystemExit('Concat completion evidence is not the expected seed100 full result')
        processes=active_training()
        unexpected={p:c for p,c in processes.items() if p!=OLD_PYTHON}
        if unexpected:raise SystemExit('Another training process exists; refusing duplicate queue: '+repr(unexpected))
        oldcmd=cmdline(OLD_PYTHON)
        if oldcmd and not ('concat_r18_fpn64/full.yaml' in oldcmd and str(BATCH.relative_to(ROOT)) in oldcmd):
            raise SystemExit('Original PID has been reused; refusing to stop it')
        wrapper=cmdline(OLD_PARENT)
        if wrapper and 'bash tools/run_innovation_seed100.sh --with-concat' not in wrapper:
            raise SystemExit('Original wrapper PID has been reused')
        # Preflight uses only config validation and never starts GPU training.
        subprocess.run(['bash','tools/run_innovation_seed100.sh','--dry-run'],cwd=ROOT,check=True)
        if args.dry_run:
            print('PLAN: preserve completed Concat; close only its stalled finished output/wrapper; launch remaining ten with detached file logging.')
            return
        if wrapper:
            os.kill(OLD_PARENT,signal.SIGSTOP)
            # Freeze the wrapper first so finishing the old print cannot launch CMX.
            now=active_training()
            if any(pid!=OLD_PYTHON for pid in now):
                os.kill(OLD_PARENT,signal.SIGCONT)
                raise SystemExit('Queue advanced during inspection; refusing to interrupt new training')
            os.kill(OLD_PARENT,signal.SIGKILL)
        if oldcmd:
            os.kill(OLD_PYTHON,signal.SIGKILL)
        teecmd=cmdline(OLD_TEE)
        if 'tee runs/innovation/seed100_20261022_133522_27594/concat_r18_fpn64/full.log' in teecmd:
            os.kill(OLD_TEE,signal.SIGKILL)
        stamp=datetime.datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
        log=ROOT/'runs/innovation'/('seed100_remaining_'+stamp+'.log')
        env=os.environ.copy();env.setdefault('OMP_NUM_THREADS','2');env.setdefault('MKL_NUM_THREADS','2')
        env['PYTHONUNBUFFERED']='1'
        # Existing launcher defaults to the ten methods only, so Concat is not rerun.
        with log.open('x') as output:
            process=subprocess.Popen(['bash','tools/run_innovation_seed100.sh'],cwd=ROOT,env=env,
                stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,
                start_new_session=True,close_fds=True)
        state={'pid':process.pid,'log':str(log),'completed_concat':str(receipt_path),
               'selection':'ten innovation methods only','seed':100,'detached':True}
        temp=STATE.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2));os.replace(temp,STATE)
        print('Detached remaining queue started. PID:',process.pid)
        print('Concat result preserved:',receipt_path)
        print('Log:',log)
        print('View log: tail -n 20 -F '+str(log))
if __name__=='__main__':main()

