from openai import OpenAI
from sentence_transformers import SentenceTransformer
from dataset_config.base_config import DatasetConfig
from config import EMBEDDING_MODEL_PATH
import faiss
import pickle


class PolicyReader:
    def __init__(
        self,
        llm_config: dict = None,
        dataset_config: DatasetConfig = None,
    ):
        self.llm_config = llm_config or {}
        self.dataset_config = dataset_config
        self.client = OpenAI(
            api_key=llm_config.get("api_key"), base_url=llm_config.get("base_url")
        )
        self.audit_idea = []

    def load_faiss_index(self, index_path, chunks_path):
        index = faiss.read_index(index_path)
        with open(chunks_path, "rb") as f:
            chunks = pickle.load(f)
        return index, chunks

    def search_similar(
        self,
        query: str,
        top_k,
        index_path,
        chunks_path,
    ):

        model = SentenceTransformer(
            model_name_or_path=EMBEDDING_MODEL_PATH,
            device="cuda",
        )
        index, chunks = self.load_faiss_index(
            index_path=index_path, chunks_path=chunks_path
        )

        query_vec = model.encode([query], normalize_embeddings=True).astype("float32")

        distances, indices = index.search(query_vec, top_k)

        results = []
        total_chunks = len(chunks)

        for i, idx in enumerate(indices[0]):
            merged_texts = []

            if idx - 1 >= 0 and chunks[idx - 1]["filename"] == chunks[idx]["filename"]:
                merged_texts.append(chunks[idx - 1]["content"])

            merged_texts.append(chunks[idx]["content"])

            if (
                idx + 1 < total_chunks
                and chunks[idx + 1]["filename"] == chunks[idx]["filename"]
            ):
                merged_texts.append(chunks[idx + 1]["content"])

            merged_content = "\n".join(merged_texts)

            results.append(
                {
                    "score": distances[0][i],
                    "content": merged_content,
                    "filename": chunks[idx]["filename"],
                    "chunk_id": chunks[idx]["chunk_id"],
                }
            )

        return results

    def run_chatbot(self):
        index_path = self.dataset_config.index_path
        chunks_path = self.dataset_config.chunks_path

        messages = self.dataset_config.get_messages(agent_type="policy_reader_1")
        messages[1]["content"] = messages[1]["content"].format(
            data_info=self.dataset_config.data_info
        )

        response = self.client.chat.completions.create(
            model=self.llm_config.get("model"),
            messages=messages,
            stream=False,
            temperature=0.6,
        )
        potential_anomalies = response.choices[0].message.content.strip()
        print("=== 潜在异常可能点 ===")
        print(potential_anomalies)

        anomaly_points = self.parse_anomaly_points(potential_anomalies)

        all_retrieved_results = []
        for i, anomaly_point in enumerate(anomaly_points):
            print(f"\n🔍 为异常点 {i + 1} 检索相关片段...")
            results = self.search_similar(
                anomaly_point, top_k=1, index_path=index_path, chunks_path=chunks_path
            )

            for j, res in enumerate(results):
                res["anomaly_point"] = anomaly_point
                res["anomaly_point_id"] = i + 1
                all_retrieved_results.append(res)

                print(f"【异常点 {i + 1} - 片段 {j + 1}】相似度：{res['score']:.4f}")
                print(f"文件：{res['filename']}")
                print(f"内容：{res['content'][:200]}...\n")

        messages = self.dataset_config.get_messages(agent_type="policy_reader_2")

        formatted_retrieved_info = self.format_retrieved_info(all_retrieved_results)

        messages[1]["content"] = messages[1]["content"].format(
            potential_anomalies=potential_anomalies,
            retrieved_policy_info=formatted_retrieved_info,
            data_info=self.dataset_config.data_info,
        )

        response = self.client.chat.completions.create(
            model=self.llm_config.get("model"),
            messages=messages,
            stream=False,
            temperature=0.6,
        )

        audit_ideas = response.choices[0].message.content.strip()
        print("=== 最终审计思路 ===")
        print(audit_ideas)

        return audit_ideas

    def parse_anomaly_points(self, anomalies_text):
        points = []
        lines = anomalies_text.split("\n")
        current_point = ""

        for line in lines:
            line = line.strip()
            if line.startswith(
                (
                    "1.",
                    "2.",
                    "3.",
                    "4.",
                    "5.",
                    "6.",
                    "7.",
                    "8.",
                    "9.",
                    "10.",
                    "11.",
                    "12.",
                    "13.",
                    "14.",
                    "15.",
                    "16.",
                    "17.",
                    "18.",
                    "19.",
                    "20.",
                )
            ):
                if current_point:
                    points.append(current_point.strip())
                current_point = line
            elif current_point and line:
                current_point += " " + line

        if current_point:
            points.append(current_point.strip())

        while len(points) < 10:
            points.append("")

        return points

    def format_retrieved_info(self, retrieved_results):
        formatted_info = []
        for i, res in enumerate(retrieved_results):
            formatted_info.append(
                f"【检索结果 {i + 1}】\n"
                f"关联异常点ID: {res['anomaly_point_id']}\n"
                f"异常点内容: {res['anomaly_point']}\n"
                f"检索分数: {res['score']:.4f}\n"
                f"文件名称: {res['filename']}\n"
                f"政策内容: {res['content']}\n"
            )
        return "\n".join(formatted_info)
