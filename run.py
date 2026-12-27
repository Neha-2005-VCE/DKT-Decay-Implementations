import sys
import argparse
from edustudio.quickstart import run_edustudio

def main():
    parser = argparse.ArgumentParser(description="Run Deep Knowledge Tracing (DKT) with Memory Decay Models")
    parser.add_argument(
        '--decay', 
        type=str, 
        default='exp', 
        choices=['exp', 'log', 'sig', 'inv', 'step', 'pol', 'rem', 'non'],
        help="Decay function: exp (exponential), log (logarithmic), sig (sigmoid), inv (inverse), step, pol (polynomial), rem (remove), non (no decay)"
    )
    parser.add_argument(
        '--epochs', 
        type=int, 
        default=3, 
        help="Number of epochs to train (default: 3 for fast CPU evaluation)"
    )
    parser.add_argument(
        '--dataset', 
        type=str, 
        default='Bridge2Algebra_0607',
        choices=['Bridge2Algebra_0607', 'Eedi_20_T34', 'ASSIST_1213'],
        help="Dataset to use (default: Bridge2Algebra_0607)"
    )
    parser.add_argument(
        '--model', 
        type=str, 
        default='AKT',
        help="Knowledge tracing model (default: AKT)"
    )
    parser.add_argument(
        '--device', 
        type=str, 
        default='cpu',
        help="Compute device: 'cpu' or 'cuda:0' (default: cpu)"
    )

    args = parser.parse_args()
    # Reset sys.argv so edustudio's internal argument parser doesn't conflict with our custom arguments
    sys.argv = [sys.argv[0]]

    print("=" * 60)
    print("Starting Experiment:")
    print(f"  - Dataset:        {args.dataset}")
    print(f"  - Model:          {args.model}")
    print(f"  - Decay Function: {args.decay}")
    print(f"  - Epochs:         {args.epochs}")
    print(f"  - Device:         {args.device}")
    print("=" * 60)

    if args.model == 'RKT':
        datatpl_cls = 'RKTDataTPL'
    elif args.model == 'DKTForget':
        datatpl_cls = 'DKTForgetDataTPL'
    else:
        datatpl_cls = 'KTInterCptUnfoldDataTPL'

    modeltpl_cfg = {'cls': args.model}
    if args.model != 'DKT':
        modeltpl_cfg['decay_function'] = args.decay

    run_edustudio(
        dataset=args.dataset,
        cfg_file_name=None,
        traintpl_cfg_dict={
            'cls': 'GeneralTrainTPL',
            'decay_function': args.decay,
            'device': args.device,
            'epoch_num': args.epochs,
        },
        datatpl_cfg_dict={
            'cls': datatpl_cls
        },
        modeltpl_cfg_dict=modeltpl_cfg,
        evaltpl_cfg_dict={
            'clses': ['PredictionEvalTPL'],
        }
    )

if __name__ == '__main__':
    main()
