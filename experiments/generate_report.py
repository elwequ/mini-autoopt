"""Generate the final MiniAutoOPT research report without API requests."""
import argparse
import json
from pathlib import Path
from src.writer import generate_report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark',type=Path,default=Path('results/benchmark/main'))
    p.add_argument('--analytical',type=Path,default=Path('results/analytical'))
    p.add_argument('--analysis',type=Path,default=Path('results/analysis'))
    p.add_argument('--visualization',type=Path,default=Path('results/visualization'))
    p.add_argument('--output',type=Path,default=Path('results/reports/final'))
    p.add_argument('--notes',type=Path,default=None)
    args=p.parse_args(argv)
    result=generate_report(args.benchmark,args.analytical,args.analysis,args.visualization,args.output,notes=args.notes)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
