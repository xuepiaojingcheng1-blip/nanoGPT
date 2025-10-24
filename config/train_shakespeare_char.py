# 训练一个微型的字符级莎士比亚模型
# 适合在MacBook等设备上调试和实验

out_dir = 'out-shakespeare-char'  # 输出目录
eval_interval = 250  # 评估间隔，保持频繁因为会过拟合
eval_iters = 200  # 每次评估的迭代次数
log_interval = 10  # 日志打印间隔，不要打印太频繁

# 我们预期在这个小数据集上会过拟合，所以只在验证集改善时保存
always_save_checkpoint = False

wandb_log = False  # 可通过命令行覆盖
wandb_project = 'shakespeare-char'  # Weights & Biases项目名
wandb_run_name = 'mini-gpt'  # 运行名称

dataset = 'shakespeare_char'  # 数据集名称
gradient_accumulation_steps = 1  # 梯度累积步数
batch_size = 64  # 批次大小
block_size = 256  # 上下文长度，最多256个前序字符

# 小型GPT模型 :)
n_layer = 6  # Transformer层数
n_head = 6  # 注意力头数
n_embd = 384  # 嵌入维度
dropout = 0.2  # Dropout率

learning_rate = 1e-3  # 学习率，小型网络可以设置稍高一些
max_iters = 5000  # 最大训练迭代次数
lr_decay_iters = 5000  # 学习率衰减迭代次数，通常等于max_iters
min_lr = 1e-4  # 最小学习率，通常是learning_rate / 10
beta2 = 0.99  # Adam优化器的beta2参数，设置稍大因为每次迭代的token数较少

warmup_iters = 100  # 学习率预热迭代次数，不是特别必要

# 在MacBook上还可以添加以下配置
# device = 'cpu'  # 仅在CPU上运行
# compile = False  # 不使用torch编译模型
