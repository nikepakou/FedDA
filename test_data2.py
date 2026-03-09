import sys
import os

# 添加路径
sys.path.insert(0, 'fedda_cyclic')
os.chdir('fedda_cyclic')

try:
    from fedda.dataset import load_data_fed_chaos
    print("正在加载数据...")
    train, val = load_data_fed_chaos()
    print(f'数据加载成功！')
    print(f'Train datasets: {len(train)}')
    print(f'Val datasets: {len(val)}')
    for i, (t, v) in enumerate(zip(train, val)):
        print(f'  Client {i}: Train={len(t)}, Val={len(v)}')
except Exception as e:
    print(f"错误：{e}")
    import traceback
    traceback.print_exc()
