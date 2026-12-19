"""
脚本1: 下载币安历史数据
支持指定时间段下载和增量更新
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import pandas as pd
from datetime import datetime, timedelta
from src.data_downloader import BinanceDataDownloader
from src.utils import setup_logger, load_config, ensure_dir

def main():
    parser = argparse.ArgumentParser(description='Download Binance historical kline data')
    
    # 必需参数
    parser.add_argument('--symbol', type=str, default='BTCUSDT', 
                       help='Trading pair, e.g. BTCUSDT, ETHUSDT')
    parser.add_argument('--interval', type=str, default='15m',
                       help='Kline interval: 1m, 5m, 15m, 30m, 1h, 4h, 1d')
    
    # 时间参数
    parser.add_argument('--start_date', type=str, default=None,
                       help='Start date, format: YYYY-MM-DD')
    parser.add_argument('--end_date', type=str, default=None,
                       help='End date, format: YYYY-MM-DD, default current date')
    parser.add_argument('--days', type=int, default=None,
                       help='Or specify recent N days')
    
    # 保存路径
    parser.add_argument('--output_dir', type=str, default='data/raw',
                       help='Output directory')
    parser.add_argument('--output_file', type=str, default=None,
                       help='Output filename, optional')
    
    # 增量更新
    parser.add_argument('--incremental', action='store_true',
                       help='Incremental update: append new data to existing file')
    parser.add_argument('--update', action='store_true',
                       help='Update existing file with latest data')
    
    args = parser.parse_args()
    
    # 设置日志
    logger = setup_logger('logs/data_download.log', level='INFO')
    
    logger.info("="*60)
    logger.info("Download Binance Data")
    logger.info("="*60)
    
    # 确保输出目录存在
    ensure_dir(args.output_dir)
    
    # 初始化下载器
    downloader = BinanceDataDownloader()
    
    # 生成文件名
    if args.output_file:
        filename = args.output_file
    elif args.start_date:
        filename = f"{args.symbol}_{args.interval}_{args.start_date.replace('-', '')}_{args.end_date.replace('-', '') if args.end_date else 'now'}.csv"
    else:
        filename = f"{args.symbol}_{args.interval}_{args.days if args.days else 365}days.csv"
    
    output_path = os.path.join(args.output_dir, filename)
    
    # 增量更新模式
    if args.incremental or args.update:
        if os.path.exists(output_path):
            logger.info(f"检测到现有文件: {output_path}")
            existing_df = pd.read_csv(output_path)
            existing_df['datetime'] = pd.to_datetime(existing_df['datetime'])
            
            last_date = existing_df['datetime'].max()
            logger.info(f"现有数据最后日期: {last_date}")
            logger.info(f"现有数据条数: {len(existing_df):,}")
            
            # 计算需要下载的时间范围（从最后日期+1开始）
            start_date = (last_date + timedelta(minutes=1)).strftime('%Y-%m-%d')
            end_date = args.end_date or datetime.now().strftime('%Y-%m-%d')
            
            logger.info(f"增量下载范围: {start_date} 至 {end_date}")
            
            # 下载新数据
            try:
                new_df = downloader.download_klines(
                    symbol=args.symbol,
                    interval=args.interval,
                    start_date=start_date,
                    end_date=end_date,
                    save_path=None  # 暂不保存
                )
                
                if new_df.empty:
                    logger.info("没有新数据需要下载")
                    return
                
                logger.info(f"新下载数据: {len(new_df):,} 条")
                
                # 合并数据
                combined_df = pd.concat([existing_df, new_df], ignore_index=True)
                
                # 去重（基于timestamp）
                combined_df = combined_df.drop_duplicates(subset=['timestamp'], keep='last')
                combined_df = combined_df.sort_values('timestamp').reset_index(drop=True)
                
                logger.info(f"合并后总数据: {len(combined_df):,} 条")
                logger.info(f"新增数据: {len(combined_df) - len(existing_df):,} 条")
                
                # 保存合并后的数据
                combined_df.to_csv(output_path, index=False)
                logger.info(f"数据已保存到: {output_path}")
                
                logger.info(f"\n✅ 增量更新成功！")
                logger.info(f"时间范围: {combined_df['datetime'].min()} 至 {combined_df['datetime'].max()}")
                
            except Exception as e:
                logger.error(f"增量下载出错: {e}")
                import traceback
                logger.error(traceback.format_exc())
        else:
            logger.warning(f"文件不存在，将执行完整下载: {output_path}")
            args.incremental = False
            args.update = False
    
    # 完整下载模式
    if not args.incremental and not args.update:
        # 确定时间范围
        if args.days:
            end_date = None
            start_date = None
            logger.info(f"下载最近 {args.days} 天的数据")
        elif args.start_date:
            start_date = args.start_date
            end_date = args.end_date
            logger.info(f"下载时间段: {start_date} 至 {end_date or '现在'}")
        else:
            # 默认下载最近365天
            days = 365
            end_date = None
            start_date = None
            logger.info(f"使用默认设置，下载最近 {days} 天的数据")
        
        # 下载数据
        try:
            df = downloader.download_klines(
                symbol=args.symbol,
                interval=args.interval,
                start_date=start_date,
                end_date=end_date,
                days=args.days if args.days else (365 if not start_date else None),
                save_path=output_path
            )
            
            if df.empty:
                logger.error("下载失败或没有数据")
                return
            
            logger.info(f"\n✅ 下载成功！")
            logger.info(f"文件: {output_path}")
            logger.info(f"数据条数: {len(df):,}")
            logger.info(f"时间范围: {df['datetime'].min()} 至 {df['datetime'].max()}")
            logger.info(f"列: {list(df.columns)}")
            
        except Exception as e:
            logger.error(f"下载出错: {e}")
            import traceback
            logger.error(traceback.format_exc())


if __name__ == "__main__":
    main()
