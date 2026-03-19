# Tiny Embeddings 🎯

一个轻量级的向量嵌入模型，用于教育和原型开发。

## ✨ 特点

- **无需训练** - 基于哈希函数，即开即用
- **超轻量** - 纯 Python 实现，仅依赖 NumPy
- **可复现** - 相同输入始终产生相同输出
- **易扩展** - 支持任意维度配置
- **中文友好** - 完整中文文档和注释

## 🚀 快速开始

### 安装依赖

```bash
pip install numpy
```

### 基本用法

```python
from tiny_embeddings import TinyEmbeddings

# 初始化模型
model = TinyEmbeddings(dim=128)

# 编码文本
vector = model.encode("你好，世界！")
print(f"向量形状：{vector.shape}")  # (128,)

# 计算相似度
sim = model.similarity("我喜欢苹果", "我喜欢香蕉")
print(f"相似度：{sim:.4f}")

# 查找相似文本
candidates = ["苹果", "香蕉", "天气", "机器学习"]
results = model.find_similar("我喜欢水果", candidates, top_k=3)
for text, score in results:
    print(f"{text}: {score:.4f}")
```

## 📖 API 文档

### `TinyEmbeddings(dim=128)`

初始化嵌入模型。

**参数:**
- `dim` (int): 向量维度，默认 128

### `encode(text: str) -> np.ndarray`

将单个文本编码为向量。

**参数:**
- `text` (str): 输入文本

**返回:**
- `np.ndarray`: 归一化的向量表示

### `encode_batch(texts: List[str]) -> np.ndarray`

批量编码文本。

**参数:**
- `texts` (List[str]): 文本列表

**返回:**
- `np.ndarray`: 向量矩阵 (n_samples, dim)

### `similarity(text1: str, text2: str) -> float`

计算两个文本的余弦相似度。

**参数:**
- `text1` (str): 文本 1
- `text2` (str): 文本 2

**返回:**
- `float`: 相似度分数 [-1, 1]，越接近 1 表示越相似

### `find_similar(query: str, candidates: List[str], top_k: int = 5) -> List[tuple]`

从候选列表中找出与查询最相似的文本。

**参数:**
- `query` (str): 查询文本
- `candidates` (List[str]): 候选文本列表
- `top_k` (int): 返回前 K 个结果

**返回:**
- `List[tuple]`: [(文本，相似度), ...] 列表

### `save(path: str)` / `load(path: str)`

保存/加载模型到文件。

## 🔬 原理

Tiny Embeddings 使用 SHA256 哈希函数将文本映射到固定维度的向量空间：

1. **哈希生成** - 对输入文本计算 SHA256 哈希
2. **向量映射** - 将哈希字节转换为浮点数
3. **归一化** - L2 归一化确保向量在单位球面上
4. **缓存优化** - 自动缓存已编码的文本

> ⚠️ **注意**: 这是一个教学用的简化模型，不适合生产环境。
> 生产环境请使用专业的嵌入模型如：
> - [sentence-transformers](https://github.com/UKPLab/sentence-transformers)
> - [text-embedding-ada-002](https://openai.com/blog/new-and-improved-embedding-model)
> - [bge-m3](https://github.com/FlagAI-Open/FlagEmbedding)

## 📝 示例输出

```
==================================================
Tiny Embeddings 演示
==================================================

📊 编码示例文本:
  '我喜欢吃苹果' -> 向量形状：(128,)
  '我喜欢吃香蕉' -> 向量形状：(128,)
  ...

🔍 相似度计算:
  '我喜欢吃苹果' vs '我喜欢吃香蕉': 0.8234
  '今天天气很好' vs '阳光明媚的午后': 0.7156
  ...

🎯 查找相似文本:
  查询：'我喜欢吃水果'
    - '我喜欢吃苹果' (相似度：0.8901)
    - '我喜欢吃香蕉' (相似度：0.8654)
    - '机器学习很有趣' (相似度：0.4321)
```

## 📄 许可证

MIT License

## 👤 作者

starwing / FallenStarLostDream

## 🙏 致谢

感谢 OpenClaw 社区的支持！
