"""Command-line entry point for offline visualization of benchmark analysis."""
import argparse
import json
from src.visualization import render


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis',default='results/analysis')
    parser.add_argument('--output',default='results/visualization')
    parser.add_argument('--dpi',type=int,default=300)
    args=parser.parse_args(argv)
    print(json.dumps(render(args.analysis,args.output,dpi=args.dpi),indent=2,ensure_ascii=False))


if __name__=='__main__':
    main()
