from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gensim.models import Word2Vec
from sklearn.decomposition import PCA

AUTHOR = "刘凌羽 张溢慧 吴丽君"


def load_corpus(data_path: Path) -> list[list[str]]:
    """读取语料文件并转成句子列表"""
    sentences: list[list[str]] = []
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            tokens = line.strip().split()
            if tokens:
                sentences.append(tokens)

    if not sentences:
        raise ValueError(f"语料为空，请检查文件内容: {data_path}")

    return sentences


def train_model(sentences: list[list[str]]) -> Word2Vec:
    """训练 Word2Vec 词向量模型。
    参数是分词后的句子列表，返回训练完成的模型对象。
    """
    model = Word2Vec(
        sentences=sentences,
        vector_size=100,
        window=4,
        min_count=1,
        workers=1,
        sg=1,
        epochs=120,
        seed=42,
    )
    return model


def plot_word_vectors(model: Word2Vec, words: list[str], output_path: Path) -> list[str]:
    """把指定词的向量降到二维并画散点图。
    """
    # 只保留“模型词表中存在”的词，避免画图时报错
    valid_words = [w for w in words if w in model.wv]
    if len(valid_words) < 2:
        raise ValueError("可视化至少需要 2 个在词表中的词。")

    vectors = [model.wv[w] for w in valid_words]
    points_2d = PCA(n_components=2, random_state=42).fit_transform(vectors)

    plt.figure(figsize=(10, 8))
    plt.scatter(points_2d[:, 0], points_2d[:, 1], c="tab:blue", s=60)

    for i, word in enumerate(valid_words):
        plt.annotate(word, (points_2d[i, 0], points_2d[i, 1]), fontsize=10)

    plt.title("Word2Vec: 2D Distribution of 10 Word Vectors")
    plt.xlabel("PCA Dimension 1")
    plt.ylabel("PCA Dimension 2")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()

    return valid_words


def parse_args() -> argparse.Namespace:
    """解析命令行参数，便于替换数据或输出位置。"""
    parser = argparse.ArgumentParser(description="训练 Word2Vec 并可视化词向量")
    parser.add_argument("--data", type=Path, default=Path("data/corpus.txt"), help="语料文件路径")
    parser.add_argument(
        "--model_path",
        type=Path,
        default=Path("models/word2vec.model"),
        help="训练后模型保存路径",
    )
    parser.add_argument(
        "--plot_path",
        type=Path,
        default=Path("outputs/word_vectors_distribution.png"),
        help="词向量分布图保存路径",
    )
    parser.add_argument(
        "--words",
        type=str,
        default="data,model,algorithm,training,feature,vector,network,learning,prediction,analysis",
        help="要可视化的词（英文逗号分隔）",
    )
    return parser.parse_args()


def main() -> None:
    """程序主入口：读取数据 -> 训练模型 -> 保存模型 -> 生成图片。"""
    args = parse_args()

    data_path = args.data
    model_path = args.model_path
    plot_path = args.plot_path
    words = [w.strip() for w in args.words.split(",") if w.strip()]

    print(f"Author: {AUTHOR}")
    print(f"[1/4] Loading corpus from: {data_path}")
    sentences = load_corpus(data_path)
    print(f"Loaded {len(sentences)} sentences.")

    print("[2/4] Training Word2Vec model...")
    model = train_model(sentences)

    print(f"[3/4] Saving model to: {model_path}")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))

    print(f"[4/4] Plotting vectors to: {plot_path}")
    used_words = plot_word_vectors(model, words, plot_path)

    print("Done.")
    print(f"Words in plot ({len(used_words)}): {', '.join(used_words)}")


if __name__ == "__main__":
    main()
