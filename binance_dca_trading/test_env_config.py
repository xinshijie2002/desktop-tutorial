"""
测试 .env 配置是否正确
"""

import sys
import os

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import (
    load_env,
    get_demo_api_key,
    get_demo_api_secret,
    validate_demo_credentials
)

def main():
    print("=" * 60)
    print("Environment Configuration Test")
    print("=" * 60)
    print()
    
    # 加载环境变量
    load_env()
    
    # 检查.env文件
    if os.path.exists('.env'):
        print("✓ .env file found")
    else:
        print("✗ .env file not found")
        print("  Run: cp .env.template .env")
        print()
    
    # 验证Demo API密钥
    print("\n--- Demo Trading API ---")
    if validate_demo_credentials():
        print("✓ Demo API credentials configured")
        api_key = get_demo_api_key()
        api_secret = get_demo_api_secret()
        if api_key and api_secret:
            print(f"  API Key: {api_key[:10]}...{api_key[-4:]}")
            print(f"  API Secret: {api_secret[:10]}...{api_secret[-4:]}")
    else:
        print("✗ Demo API credentials not found")
        print("  Edit .env and fill in:")
        print("    BINANCE_DEMO_API_KEY=your_key")
        print("    BINANCE_DEMO_API_SECRET=your_secret")
    
    print()
    print("=" * 60)
    print("\nTest completed!")
    print()
    
    # 给出建议
    if not os.path.exists('.env'):
        print("Next steps:")
        print("  1. cp .env.template .env")
        print("  2. Edit .env and fill in your API keys")
        print("  3. Run this test again")
    elif not validate_demo_credentials():
        print("Next steps:")
        print("  1. Edit .env file")
        print("  2. Fill in BINANCE_DEMO_API_KEY and BINANCE_DEMO_API_SECRET")
        print("  3. Run this test again")
    else:
        print("✓ Configuration looks good!")
        print("\nYou can now run:")
        print("  python scripts/5_demo_trading_ws.py --model_file xxx.pkl")


if __name__ == "__main__":
    main()
