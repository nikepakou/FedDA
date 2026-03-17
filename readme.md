## 项目简介

本项目是一个基于 PyTorch、MMsegmentation 和 Flower 联邦学习框架的联邦学习项目。该项目旨在通过联邦学习在保护数据隐私的前提下，使多个客户端（例如不同的设备或数据源）能够协同训练图像分割模型。PyTorch 是一个流行的深度学习框架，提供强大的功能和灵活性。MMsegmentation 是一个基于 PyTorch 构建的开源图像分割库，提供多种分割模型和工具。Flower 是一个开源的联邦学习框架，促进联邦学习中客户端与服务器之间的通信与协作。通过结合这三个组件，本项目可以在确保数据安全和隐私的同时高效地进行分布式训练。它适用于需要在多个数据源上训练图像分割模型的场景。

## 项目架构

本仓库包含**两种用于跨域医学图像分割的联邦学习训练策略**：

### 1. **fedda_joint** - 联合训练模式（FedAvg 基线）

**目标：**

- 实现**标准的联邦平均（FedAvg）联合训练**
- 所有客户端协同训练一个共享的全局模型
- 使用**对抗性域适应**技术来处理不同模态（CT/MR）之间的域偏移

**主要特点：**

- 客户端使用全局模型特征作为参考进行常规训练
- 配置：`fraction-fit = 1`（所有客户端参与每一轮训练）
- 采用基于判别器的域适应
- 适用场景：所有客户端共同优化同一个全局模型的传统联邦学习场景

### 2. **fedda_cyclic** - 循环训练模式（创新策略）

**目标：**

- 实现**循环联邦学习**策略
- 客户端在循环链中**传递特征信息**
- 每个客户端使用**前一个客户端的特征**来指导当前训练

**主要特点：**

- 客户端之间的特征传递机制
- 配置：`fraction-fit = 0.5`（每轮 50% 的客户端参与）
- 循环客户端选择：`select_client = (current_client + 1) % total_clients`
- 跨域的渐进式知识传递
- 适用场景：域增量学习和渐进式适应场景

### 对比表格

| 特性           | fedda_joint             | fedda_cyclic              |
| -------------- | ----------------------- | ------------------------- |
| **训练策略**   | 联合训练 (FedAvg)       | 循环训练                  |
| **特征来源**   | 全局模型特征            | 前序客户端特征            |
| **客户端参与** | 全部客户端 (fraction=1) | 部分客户端 (fraction=0.5) |
| **知识流动**   | 中心化聚合              | 循环传递                  |
| **域适应方法** | 对抗性域适应            | 循环特征引导的域适应      |
| **适用场景**   | 标准联邦学习            | 域增量学习                |

### 共同特性

两个实现都：

- 基于 **Flower** 联邦学习框架
- 使用 **Segformer** 作为分割骨干网络
- 支持**多模态医学图像**（CT 和 MR）
- 包含用于域适应的**判别器网络**
- 使用相同的数据集结构（`data/fed_chaos/client{0,1}`）

---

## 快速开始

### 前置条件

- **Python**：确保系统已安装 Python，本项目兼容 Python 3.8 及以上版本
- **依赖项**：本项目依赖多个库，包括 PyTorch、MMsegmentation 和 Flower。确保已安装这些库。可以使用 pip 安装：

Windows gitbash 安装依赖项

```bash
conda create -n fedda python=3.9
conda activate fedda
pip install "numpy<2"
pip install "opencv-python==4.8.1.78"
pip install torch==2.0.0 torchvision==0.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install setuptools==69.5.1
pip install mmcv-full==1.7.2 -f https://download.openmmlab.com/mmcv/dist/cpu/torch2.0/index.html
pip install mmsegmentation==0.30.0
pip install flwr==1.23.0
pip install "flwr[simulation]"
```

### 项目结构

项目组织如下：

```
data/                     # 数据集存储目录
  └── fed_chaos/
      ├── client0/        # CT 模态（客户端 0）
      │   ├── train/
      │   │   ├── images/
      │   │   └── masks/
      │   └── test/
      │       ├── images/
      │       └── masks/
      └── client1/        # MR 模态（客户端 1）
          ├── train/
          │   ├── images/
          │   └── masks/
          └── test/
              ├── images/
              └── masks/
README.md                 # 本文件
fedda_cyclic/             # 循环训练实现
fedda_joint/              # 联合训练实现
├── fedda/
│   ├── __init__.py
│   ├── client_app.py     # 联邦学习客户端
│   ├── server_app.py     # 联邦学习服务器
│   ├── dataset.py        # 数据集加载工具
│   ├── Segformer.py      # 模型架构
│   ├── task.py           # 训练和评估任务
│   └── test.py           # 测试工具
├── pyproject.toml
└── .gitignore
```

### 数据准备

1. **生成预处理数据**：运行数据预处理脚本来准备 CHAOS 数据集：

```bash
# 从项目根目录执行
python data5.py
```

这将在 `data/fed_chaos/` 下创建以下结构：

- **客户端 0 (CT)**：CT 扫描图像，带有二值掩码（器官分割）
- **客户端 1 (MR)**：MR T2SPIR 图像，带有多类别掩码（肝脏、肾脏、脾脏）

2. **数据格式**：
   - `images/`：包含从 DICOM 文件转换的 PNG 图像
   - `masks/`：包含对应的分割掩码
     - CT：二值掩码（0=背景，1=器官）
     - MR：多类别掩码（0=背景，1=肝脏，2=右肾，3=左肾，4=脾脏）

### 启动项目

#### 选项 1：FedDA-Joint（联合训练）

```bash
cd fedda_joint
flwr run
```

**配置**（在 `pyproject.toml` 中）：

- `num-server-rounds = 100`：联邦学习轮数
- `fraction-fit = 1`：所有客户端参与每一轮
- `local-epochs = 1`：每轮本地训练 epoch 数
- `num-supernodes = 2`：客户端数量

#### 选项 2：FedDA-Cyclic（循环训练）

```bash
cd fedda_cyclic
flwr run
```

**配置**（在 `pyproject.toml` 中）：

- `num-server-rounds = 100`：联邦学习轮数
- `fraction-fit = 0.5`：每轮 50% 的客户端参与
- `local-epochs = 1`：每轮本地训练 epoch 数
- `num-supernodes = 2`：客户端数量

### 监控训练

训练过程中可以监控：

- **训练损失**：每个客户端本地训练后报告
- **Dice 分数**：分割质量的评估指标
- **模型检查点**：根据最佳 Dice 分数自动保存

### 自定义配置

#### 修改客户端数量

编辑相应项目目录中的 `pyproject.toml`：

```toml
[tool.flwr.federations.local-simulation]
options.num-supernodes = 2  # 修改此值
```

#### 修改训练超参数

在 `dataset.py` 中可以调整：

- `batch_size`：训练批次大小（默认：4）
- `img_size`：输入图像尺寸（默认：512x512）
- `num_classes`：分割类别数（默认：5）
- `normalize`：是否归一化输入图像（默认：True）

#### 使用不同的数据集

修改 `dataset.py` 中的数据加载函数：

- `load_data_fed_chaos()`：用于 CHAOS 数据集（默认）
- `load_data_cs_2()`：用于 2 客户端跨域场景
- `load_data_cs_4()`：用于 4 客户端跨域场景
