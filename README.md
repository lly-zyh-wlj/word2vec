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

## 6. main.py 函数说明（零基础友好）

- `load_corpus(data_path)`：
读取文本语料，把每一行句子切分成词列表，返回训练可直接使用的数据结构。
- `train_model(sentences)`：
用语料训练 Word2Vec 模型，输出训练好的模型对象。
- `plot_word_vectors(model, words, output_path)`：
提取指定词的向量，用 PCA 降维到二维并画图，保存为 `png` 图片。
- `parse_args()`：
读取命令行参数，方便你改数据路径、模型保存路径和要展示的词。
- `main()`：
主流程控制函数，按顺序调用以上函数完成完整任务。
