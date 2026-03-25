# Word2Vec 项目作业  Author: 刘凌羽  张溢慧 吴丽君

课程作业要求：
- 使用 Python 3.11
- 使用 Word2Vec 训练词向量
- 包含数据、代码、训练后模型、依赖文件
- 一键运行主文件后生成 10 个词向量分布图

## 1. 创建并激活环境

```bash
conda create -n w2v_hw311 python=3.11 -y
conda activate w2v_hw311
```

## 2. 安装依赖

```bash
pip install -r requirements.txt
```

## 3. 运行主程序

```bash
python main.py
```

运行成功后将生成：
- `models/word2vec.model`（这是训练好的模型）
- `outputs/word_vectors_distribution.png`（这个目录下是10 个词向量分布图）

## 4. 项目结构

```text
word2vec_homework/
├── data/
│   └── corpus.txt
├── models/
│   └── word2vec.model
├── outputs/
│   └── word_vectors_distribution.png
├── main.py
├── requirements.txt
└── README.md
```

## 5. 数据说明

`data/corpus.txt` 是一个按空格分词后的随机预料，用于训练演示用 Word2Vec 模型


