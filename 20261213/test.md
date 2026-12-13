# RAG

## 1.什么是RAG

![image-20261213155848767](C:\Users\PbSak\AppData\Roaming\Typora\typora-user-images\image-20261213155848767.png)

## 2.RAG工作流程

![image-20261213160006138](C:\Users\PbSak\AppData\Roaming\Typora\typora-user-images\image-20261213160006138.png)

![image-20261213160124425](C:\Users\PbSak\AppData\Roaming\Typora\typora-user-images\image-20261213160124425.png)

## 3.构建向量库

![image-20261213160326095](C:\Users\PbSak\AppData\Roaming\Typora\typora-user-images\image-20261213160326095.png)

### 3.1读取文档

**word**:

```python
from langchain_community.document_loaders import UnstructuredWordDocumentLoader

# pip install unstructured==0.17.2 -i https://pypi.tuna.tsinghua.edu.cn/simple
#可以保留文档结构（标题、段落等）

# #加载文档
# 底层用 unstructured 库
# 能保留文档结构（标题层级、段落分隔等）
# 适合需要结构化信息的 RAG 场景

filepath="./data/峨眉山讲解词.docx"
doc_loader = UnstructuredWordDocumentLoader(file_path=filepath,mode="elements")
doc = doc_loader.load()

print(type(doc[0]))
print(len(doc))
print(doc[0].page_content)
print(doc[0].metadata)
```

### 3.2数据清洗

  我们期望知识库的数据尽量是有序的、优质的、精简的，因此我们要删除低质量的、甚至影响理解的文本数据。我们可以使用正则匹配来去掉HTML、URL、邮箱、电话、异常字符等，同时还需要处理记载进来的文档中的一些大的异常的换行符号

**方法**：1.正则

```python
#基于正则化
from langchain_community.document_loaders import PyMuPDFLoader
import re

# 1. 加载文档
loader = PyMuPDFLoader(r"./car_info.pdf")
documents = loader.load()

# 2. 清洗文本（在分割前）
def clean_pdf_text(text: str) -> str:
    _SECTION_HEADERS = "提示信息|警告！|注意！|说明！|帮助信息|图标和插图说明"
    """清洗 PDF 提取文本中的排版折行，保留段落/标题结构。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 合并汉字之间的排版折行（如 造\n成、版\n本）
    text = re.sub(r"(?<=[\u4e00-\u9fff])\n(?=[\u4e00-\u9fff])", "", text)

    # 合并标点后的折行（如 部位，\n其他）
    text = re.sub(r"(?<=[，。；：！？、）」』])\n(?=[\u4e00-\u9fff])", "", text)

    # 在常见标题词后恢复换行，避免「提示信息警告！」粘在一起
    text = re.sub(rf"({_SECTION_HEADERS})(?=[\u4e00-\u9fff])", r"\1\n", text)

    # 多个空行压成段落分隔
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()

# 对每个文档应用清洗
from langchain_core.documents import Document

cleaned_documents = []
for doc in documents:
    cleaned_content = clean_pdf_text(doc.page_content)
    cleaned_doc = Document(
        page_content=cleaned_content,
        metadata=doc.metadata
    )
    cleaned_documents.append(cleaned_doc)
print(cleaned_documents[0])
```

**2.jionlp**

```python
#基于jionlp库清洗

from langchain_core.documents import Document
from langchain_community.document_loaders import PyMuPDFLoader
import jionlp as jio

#例1
text = "请拨打电话13800138000，或400-123-4567"

jio.clean_text(text)           # 一键清洗：HTML、URL、邮箱、电话、异常字符
jio.remove_phone_number(text)  # 只删电话
jio.remove_email(text)         # 只删邮箱
jio.remove_url(text)           # 只删 URL
jio.split_sentence(text)       # 中文分句（做 chunk 很有用）

print(jio.clean_text(text))


#例2

from langchain_community.document_loaders import PyMuPDFLoader
import jionlp as jio

# 1. 加载
docs = PyMuPDFLoader("car_info.pdf").load()
print(docs[10])

print("--------------------------------")

# 2. 文档级清洗（切块前）
for doc in docs:
    doc.page_content = jio.clean_text(doc.page_content)

```

### 3.3文本分割

![image-20261213161300192](C:\Users\PbSak\AppData\Roaming\Typora\typora-user-images\image-20261213161300192.png)

![image-20261213161315739](C:\Users\PbSak\AppData\Roaming\Typora\typora-user-images\image-20261213161315739.png)

![image-20261213161331051](C:\Users\PbSak\AppData\Roaming\Typora\typora-user-images\image-20261213161331051.png)

```python
''' 
RecursiveCharacterTextSplitter 递归字符文本分割

将按不同的字符递归地分割(按照这个优先级["\n\n", "\n", " ", ""])，
这样就能尽量把所有和语义相关的内容尽可能长时间地保留在同一位置
RecursiveCharacterTextSplitter需要关注的是4个参数：

* separators - 分隔符字符串数组
* chunk_size - 每个文档的字符数量限制
* chunk_overlap - 两份文档重叠区域的长度
* length_function - 长度计算函数
'''
from langchain_text_splitters import RecursiveCharacterTextSplitter
# 定义文本切割器,按句子进行分割
text_splitter = RecursiveCharacterTextSplitter(
    # 设置分隔符，这里使用 ".!?" 来匹配句子结束符号
    separators=["\n\n", "\n", "(?<=\。！？ )", " ", ""],
    # 设置每个片段的最大长度 chunk_size 一般根据文档内容或大小来设置,
    chunk_size=50,
    # 设置每个片段之间的重叠字符数量   chunk_overlap = chunk_size * 20% 或 30%
    chunk_overlap=10,
    # 设置是否长内容优先
    length_function=len
)

# 对文本进行分割
text =""" 
LangChain: 一个让你的LLM变得更强大的开源框架。
LangChain 就是一个 LLM 编程框架，你想开发一个基于 LLM 应用，需要什么组件它都有，
直接使用就行；甚至针对常规的应用流程，它利用链(LangChain中Chain的由来)这个概念已经内置标准化方案了。
下面我们从新兴的大语言模型（LLM）技术栈的角度来看看为何它的理念这么受欢迎。
"""
texts = text_splitter.split_text(text)
print(texts)

# split_docs = text_splitter.split_documents(pdf_pages)
# print(f"切分后的文件数量：{len(split_docs)}")
# print(f"切分后的字符数（可以用来大致评估 token 数）：{sum([len(doc.page_content) for doc in split_docs])}")
```

### 3.4文本向量嵌入（**Embedding**）

![image-20261213161531649](C:\Users\PbSak\AppData\Roaming\Typora\typora-user-images\image-20261213161531649.png)

```python
from langchain_ollama import OllamaEmbeddings
embedding_model = OllamaEmbeddings(model="qwen3-embedding:0.6b")

# #测试词嵌入模型
text = "这是一个测试文本。"
embedding = embedding_model.embed_query(text)
print(f"Embedding: {embedding}")


embeddings = embedding_model.embed_documents([
    "hello world",
    "你好，世界",
    "LangChain: 一个让你的LLM变得更强大的开源框架。",
    "LangChain 就是一个 LLM 编程框架，你想开发一个基于 LLM 应用，需要什么组件它都有，直接使用就行；甚至针对常规的应用流程，它利用链(LangChain中Chain的由来)这个概念已经内置标准化方案了。下面我们从新兴的大语言模型（LLM）技术栈的角度来看看为何它的理念这么受欢迎。",
])
print(f"embeddings: {embeddings}")
print(f"embedding的长度: {len(embeddings)}")
```

### 3.5向量数据库

**milvus向量库**（docker中安装）

1.安装milvus![image-20261213162022779](C:\Users\PbSak\AppData\Roaming\Typora\typora-user-images\image-20261213162022779.png)

2.安装attu

```python
docker run -d --name attu -p 3000:3000 -e MILVUS_URL=host.docker.internal:19530 zilliz/attu:v2.5
```

```python
'''
pip install pymilvus ==2.5.10
pip install setuptools == 80.10.2

uv pip install "pymilvus==2.5.10" "setuptools==80.10.2" -i https://mirrors.aliyun.com/pypi/simple/

pip install "pymilvus[milvus_lite]"  #轻量化版本测试使用
企业里面请用dockers部署

安装后的测试脚本
'''
from pymilvus import MilvusClient

client = MilvusClient(uri="http://192.168.2.61:19530")

print("连接成功！")
print("Milvus 版本：", client.get_server_version())

client.close()  # 断开连接
```

```python
from langchain_milvus import Milvus
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
import asyncio

# 1. 加载文档
loader = PyMuPDFLoader(r"/teacher_data/wtb/教学文档/大模型教学文档/large_model/bigmodel/RAG/car_info.pdf")
docs = loader.load()

# 2. 分割文档
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=70,
    separators=["\n\n", "\n", "。", "！", "？", " ", ""]
)
split_docs = text_splitter.split_documents(docs[0:10])

# 3. 创建嵌入模型
embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b",base_url="http://192.168.1.105:11434")

# 4. 连接到 Milvus 并创建向量存储
vector= Milvus.from_documents(
    documents=split_docs,
    embedding=embeddings,
    connection_args={       # Milvus 端口（默认 19530）
        "uri": "http://192.168.2.147:19530"
    },
    collection_name="car_info_collection"  # 集合名称
)
# 直接用本地文件，uri 指定 .db 文件路径
# vector = Milvus.from_documents(
#     documents=split_docs,
#     embedding=embeddings,
#     connection_args={"uri": "/teacher_data/wtb/教学文档/大模型教学文档/milvus.db"},
#     collection_name="car_info_collection"
# )

print(vector.similarity_search("领克汽车车顶行李架最大载荷是多少?"))


asyncio.run(vector._async_milvus_client.close())  #关闭连接
```

