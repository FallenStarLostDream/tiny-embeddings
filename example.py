#!/usr/bin/env python3
"""
Tiny Embeddings 使用示例
"""

from tiny_embeddings import TinyEmbeddings
import numpy as np


def main():
    print("🎯 Tiny Embeddings 示例程序\n")
    
    # 1. 初始化模型
    print("1️⃣ 初始化模型 (dim=128)")
    model = TinyEmbeddings(dim=128)
    print(f"   向量维度：{model.dim}\n")
    
    # 2. 单文本编码
    print("2️⃣ 单文本编码")
    text = "人工智能改变世界"
    vector = model.encode(text)
    print(f"   文本：'{text}'")
    print(f"   向量形状：{vector.shape}")
    print(f"   向量前 5 个值：{vector[:5]}\n")
    
    # 3. 批量编码
    print("3️⃣ 批量编码")
    texts = [
        "春天来了",
        "夏天很热",
        "秋天收获",
        "冬天寒冷"
    ]
    vectors = model.encode_batch(texts)
    print(f"   编码 {len(texts)} 个文本")
    print(f"   矩阵形状：{vectors.shape}\n")
    
    # 4. 相似度计算
    print("4️⃣ 相似度计算")
    test_pairs = [
        ("猫喜欢吃鱼", "狗喜欢吃肉"),
        ("今天天气真好", "阳光明媚"),
        ("学习机器学习", "深度学习入门"),
        ("苹果", "香蕉"),
        ("苹果", "手机"),
    ]
    
    for t1, t2 in test_pairs:
        sim = model.similarity(t1, t2)
        emoji = "🔥" if sim > 0.7 else "💡" if sim > 0.4 else "❄️"
        print(f"   {emoji} '{t1}' vs '{t2}': {sim:.4f}")
    print()
    
    # 5. 相似文本检索
    print("5️⃣ 相似文本检索")
    candidates = [
        "机器学习",
        "深度学习",
        "自然语言处理",
        "计算机视觉",
        "数据科学",
        "Python 编程",
        "Web 开发",
        "移动应用"
    ]
    
    queries = ["AI 技术", "编程学习", "数据分析"]
    
    for query in queries:
        print(f"\n   查询：'{query}'")
        results = model.find_similar(query, candidates, top_k=3)
        for i, (text, score) in enumerate(results, 1):
            print(f"      {i}. {text} ({score:.4f})")
    
    # 6. 保存和加载
    print("\n\n6️⃣ 保存和加载模型")
    model.save("model_cache.json")
    print("   ✓ 模型已保存到 model_cache.json")
    
    new_model = TinyEmbeddings()
    new_model.load("model_cache.json")
    print("   ✓ 模型已从文件加载")
    
    # 验证加载正确
    test_text = "测试文本"
    v1 = model.encode(test_text)
    v2 = new_model.encode(test_text)
    assert np.allclose(v1, v2), "加载失败！"
    print("   ✓ 验证通过\n")
    
    print("=" * 50)
    print("✨ 示例程序运行完成！")
    print("=" * 50)


if __name__ == "__main__":
    main()
