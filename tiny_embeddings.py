"""
Tiny Embeddings - 轻量级向量嵌入模型
A simple vector embedding model for educational purposes.

Author: starwing
License: MIT
"""

import numpy as np
from typing import List, Dict, Optional
import hashlib
import json


class TinyEmbeddings:
    """
    一个简单的向量嵌入模型，使用哈希函数将文本映射到固定维度的向量空间。
    
    特点：
    - 无需训练，即开即用
    - 支持任意维度
    - 相同输入始终产生相同输出
    - 适合学习和原型开发
    """
    
    def __init__(self, dim: int = 128):
        """
        初始化嵌入模型
        
        Args:
            dim: 向量维度，默认 128
        """
        self.dim = dim
        self.vocab: Dict[str, np.ndarray] = {}
    
    def _hash_to_vector(self, text: str) -> np.ndarray:
        """
        使用哈希函数将文本转换为向量
        
        Args:
            text: 输入文本
            
        Returns:
            归一化的向量
        """
        # 使用 SHA256 生成哈希
        hash_bytes = hashlib.sha256(text.encode('utf-8')).digest()
        
        # 将哈希字节转换为浮点数向量
        vector = np.zeros(self.dim)
        for i in range(self.dim):
            byte_idx = i % len(hash_bytes)
            vector[i] = (hash_bytes[byte_idx] / 255.0) * 2 - 1  # 归一化到 [-1, 1]
        
        # L2 归一化
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        
        return vector
    
    def _tokenize(self, text: str) -> List[str]:
        """
        简单的分词函数
        
        Args:
            text: 输入文本
            
        Returns:
            词列表
        """
        # 简单的空格分词，可以扩展为更复杂的分词器
        return text.lower().split()
    
    def encode(self, text: str) -> np.ndarray:
        """
        将单个文本编码为向量
        
        Args:
            text: 输入文本
            
        Returns:
            向量表示
        """
        # 缓存查找
        if text in self.vocab:
            return self.vocab[text]
        
        # 生成向量
        vector = self._hash_to_vector(text)
        self.vocab[text] = vector
        return vector
    
    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """
        批量编码文本
        
        Args:
            texts: 文本列表
            
        Returns:
            向量矩阵 (n_samples, dim)
        """
        vectors = [self.encode(text) for text in texts]
        return np.stack(vectors)
    
    def similarity(self, text1: str, text2: str) -> float:
        """
        计算两个文本的余弦相似度
        
        Args:
            text1: 文本 1
            text2: 文本 2
            
        Returns:
            相似度分数 [-1, 1]
        """
        v1 = self.encode(text1)
        v2 = self.encode(text2)
        return float(np.dot(v1, v2))
    
    def find_similar(self, query: str, candidates: List[str], top_k: int = 5) -> List[tuple]:
        """
        从候选列表中找出与查询最相似的文本
        
        Args:
            query: 查询文本
            candidates: 候选文本列表
            top_k: 返回前 K 个结果
            
        Returns:
            [(文本，相似度), ...] 列表
        """
        scores = [(cand, self.similarity(query, cand)) for cand in candidates]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
    
    def save(self, path: str):
        """保存模型到文件"""
        data = {
            'dim': self.dim,
            'vocab': {k: v.tolist() for k, v in self.vocab.items()}
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    def load(self, path: str):
        """从文件加载模型"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.dim = data['dim']
        self.vocab = {k: np.array(v) for k, v in data['vocab'].items()}


def demo():
    """演示用法"""
    print("=" * 50)
    print("Tiny Embeddings 演示")
    print("=" * 50)
    
    # 初始化模型
    model = TinyEmbeddings(dim=128)
    
    # 示例文本
    texts = [
        "我喜欢吃苹果",
        "我喜欢吃香蕉",
        "今天天气很好",
        "阳光明媚的午后",
        "机器学习很有趣",
        "深度学习是机器学习的子集"
    ]
    
    # 编码
    print("\n📊 编码示例文本:")
    for text in texts:
        vec = model.encode(text)
        print(f"  '{text}' -> 向量形状：{vec.shape}")
    
    # 相似度计算
    print("\n🔍 相似度计算:")
    pairs = [
        ("我喜欢吃苹果", "我喜欢吃香蕉"),
        ("今天天气很好", "阳光明媚的午后"),
        ("机器学习很有趣", "深度学习是机器学习的子集"),
        ("我喜欢吃苹果", "今天天气很好"),
    ]
    
    for t1, t2 in pairs:
        sim = model.similarity(t1, t2)
        print(f"  '{t1}' vs '{t2}': {sim:.4f}")
    
    # 查找相似文本
    print("\n🎯 查找相似文本:")
    query = "我喜欢吃水果"
    results = model.find_similar(query, texts, top_k=3)
    print(f"  查询：'{query}'")
    for text, score in results:
        print(f"    - '{text}' (相似度：{score:.4f})")
    
    print("\n" + "=" * 50)


if __name__ == "__main__":
    demo()
