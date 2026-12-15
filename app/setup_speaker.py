"""Windows setup entry point; shares the Developer installer and active venv."""
import argparse
import subprocess
from app.advanced_models import install_speaker


def run(cmd, timeout, source, **kwargs):
    print(f"[Community-1] {source}", flush=True)
    result=subprocess.run(cmd,timeout=timeout,check=False,env=kwargs.get('env'))
    if result.returncode:
        raise RuntimeError(f"{source} failed (exit {result.returncode})")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu',action='store_true',help='Require CUDA build and allocation test')
    parser.add_argument('--repair',action='store_true',help='Explicitly reinstall speaker runtime')
    args=parser.parse_args()
    try:
        install_speaker(run,lambda **kw: print(kw.get('stage',''),flush=True),repair=args.repair,cuda=True if args.gpu else None)
    except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print(f"Community-1 setup failed: {exc}",flush=True)
        return 1
    print('Community-1 dependencies ready. Existing model weights are unchanged.',flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
