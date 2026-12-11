"""Command-line interface for importing cases and exporting MBE results."""
import argparse
import json
from pathlib import Path
import sys
from .mbe.analysis import CaseError, analyze
from .mbe.output import export


def main(argv=None)->int:
    parser=argparse.ArgumentParser(prog='reservoir-mbe',description='PETE 323 MBE analysis')
    sub=parser.add_subparsers(dest='module',required=True)
    mbe=sub.add_parser('mbe',help='Material balance')
    actions=mbe.add_subparsers(dest='action',required=True)
    run=actions.add_parser('run',help='Run validated MBE history analysis')
    run.add_argument('--case',type=Path,required=True,help='JSON input case')
    run.add_argument('--out',type=Path,required=True,help='Result folder')
    run.add_argument('--no-plots',action='store_true',help='Skip optional matplotlib figure')
    args=parser.parse_args(argv)
    try:
        case=json.loads(args.case.read_text(encoding='utf8'))
        result=analyze(case)
        files=export(result,args.out,not args.no_plots)
    except (ValueError,OSError,CaseError,RuntimeError,TypeError) as exc:
        print(f'Error: {exc}',file=sys.stderr)
        return 2
    print(json.dumps(result['summary'],indent=2))
    print('Saved:')
    for key,f in files.items():print(f'  {key}: {f}')
    return 0

if __name__=='__main__':raise SystemExit(main())
