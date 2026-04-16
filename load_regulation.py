import os
from typing import List
import PyPDF2
import docx2txt
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL_PATH
import numpy as np
import faiss
import pickle


MODEL_PATH = ""
DEFAULT_INDEX_PATH = ""
DEFAULT_CHUNKS_PATH = ""
POLICY_FOLDER = ""


_cached_model = None
_cached_index = None
_cached_chunks = None

def get_model():
    global _cached_model
    if _cached_model is None:
        _cached_model = SentenceTransformer(EMBEDDING_MODEL_PATH)
    return _cached_model

def get_faiss_resources(index_path: str, chunks_path: str):
    global _cached_index, _cached_chunks
    if _cached_index is None or _cached_chunks is None:
        print(f"🔄 正在加载 FAISS 索引: {index_path} 和 chunks: {chunks_path}")
        _cached_index = faiss.read_index(index_path)
        with open(chunks_path, 'rb') as f:
            _cached_chunks = pickle.load(f)
    return _cached_index, _cached_chunks


def load_documents_from_folder(folder_path: str) -> List[dict]:
    documents = []
    for filename in os.listdir(folder_path):
        filepath = os.path.join(folder_path, filename)
        try:
            if filename.endswith(".txt"):
                with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                    text = f.read()
            elif filename.endswith(".pdf"):
                with open(filepath, 'rb') as f:
                    reader = PyPDF2.PdfReader(f)
                    text = "\n".join(page.extract_text() or "" for page in reader.pages)
            elif filename.endswith(".docx"):
                text = docx2txt.process(filepath) or ""
            else:
                continue
            if not text.strip():
                print(f"⚠️ 跳过空文件: {filename}")
                continue
            documents.append({
                "filename": filename,
                "content": text,
                "filepath": filepath
            })
        except Exception as e:
            print(f"❌ 加载文件失败 {filepath}: {e}")
    return documents

def split_documents(documents: List[dict], chunk_size=500, chunk_overlap=50) -> List[dict]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", "。", "；", ".", "!", "?", " ", ""],  
        keep_separator=True
    )
    chunks = []
    for doc in documents:
        try:
            splits = text_splitter.split_text(doc["content"])
            for i, split in enumerate(splits):
                chunks.append({
                    "filename": doc["filename"],
                    "filepath": doc["filepath"],
                    "chunk_id": i,
                    "content": split
                })
        except Exception as e:
            print(f"❌ 分块失败 {doc['filename']}: {e}")
    return chunks


def embed_chunks(chunks: List[dict]) -> np.ndarray:
    model = get_model()
    texts = [chunk["content"] for chunk in chunks if chunk["content"].strip()]
    if not texts:
        raise ValueError("无有效文本用于嵌入")
    embeddings = model.encode(texts, normalize_embeddings=True)
    return embeddings

def build_and_save_faiss_index(embeddings: np.ndarray, chunks: List[dict], index_path="faiss_index.bin", chunks_path="chunks.pkl"):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings.astype('float32'))
    faiss.write_index(index, index_path)
    with open(chunks_path, 'wb') as f:
        pickle.dump(chunks, f)
    print(f"✅ FAISS 索引已保存至 {index_path}，chunks 元数据保存至 {chunks_path}")

if __name__ == "__main__":
    docs = load_documents_from_folder(POLICY_FOLDER)
    chunks = split_documents(docs)
    embeddings = embed_chunks(chunks)
    build_and_save_faiss_index(embeddings, chunks, DEFAULT_INDEX_PATH, DEFAULT_CHUNKS_PATH)
