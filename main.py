import argparse
import sys
import config


def parse_args():
    parser = argparse.ArgumentParser(
        description='A股短线策略项目 - 机器学习量化交易系统'
    )
    parser.add_argument(
        '--start-date',
        type=str,
        default=config.START_DATE,
        help=f'数据开始日期 (default: {config.START_DATE})'
    )
    parser.add_argument(
        '--end-date',
        type=str,
        default=config.END_DATE,
        help=f'数据结束日期 (default: {config.END_DATE})'
    )
    parser.add_argument(
        '--mode',
        type=str,
        choices=['data', 'feature', 'train', 'backtest', 'optimize', 'full'],
        default='full',
        help='运行模式: data=数据获取, feature=特征工程, train=模型训练, backtest=回测, optimize=参数优化, full=完整流程'
    )
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"A股短线策略项目")
    print(f"日期范围: {args.start_date} ~ {args.end_date}")
    print(f"运行模式: {args.mode}")
    print("-" * 40)

    if args.mode == 'full':
        print("完整流程待实现")
    elif args.mode == 'data':
        print("数据获取待实现")
    elif args.mode == 'feature':
        print("特征工程待实现")
    elif args.mode == 'train':
        print("模型训练待实现")
    elif args.mode == 'backtest':
        print("回测待实现")
    elif args.mode == 'optimize':
        print("参数优化待实现")


if __name__ == '__main__':
    main()
