import sys
sys.path.insert(0, 'fedda_cyclic')

from fedda.dataset import load_data_fed_chaos

print("正在加载数据...")
train, val = load_data_fed_chaos()
print(f'数据加载成功！')
print(f'Train datasets: {len(train)}')
print(f'Val datasets: {len(val)}')
for i, (t, v) in enumerate(zip(train, val)):
    print(f'  Client {i}: Train={len(t)}, Val={len(v)}')
