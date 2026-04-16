from openai import OpenAI
from dataset_config.base_config import DatasetConfig
from pprint import pprint
import json


class TableAssociation:
    def __init__(
        self,
        audit_ideas: str = "",
        llm_config: dict = None,
        dataset_config: DatasetConfig = None,
    ):
        self.audit_ideas = audit_ideas
        self.llm_config = llm_config or {}
        self.dataset_config = dataset_config
        self.client = OpenAI(
            api_key=llm_config.get("api_key"), base_url=llm_config.get("base_url")
        )

    def extract_fields_info(self, ideas) -> list:
        data_info = self.dataset_config.data_info
        for idea in ideas:
            required_fields = idea.get("required_fields", [])
            filtered_fields = [
                field
                for field in data_info["field_info"]
                if field["field_name"] in required_fields
            ]

            idea["extracted_fields_info"] = filtered_fields
        return ideas

    def run_chatbot(self):
        messages = self.dataset_config.get_messages(agent_type="table_association")
        messages[1]["content"] = messages[1]["content"].format(
            table_info=self.dataset_config.table_info,
            data_info=self.dataset_config.data_info,
            audit_ideas=self.audit_ideas,
        )
        try:
            response = self.client.chat.completions.create(
                model=self.llm_config.get("model"),
                messages=messages,
                response_format={"type": "json_object"},
                stream=False,
                temperature=0.3,
            )
            ans = response.choices[0].message.content.strip()
            print("原始响应：", ans)
            parsed_response = json.loads(ans)

            if "results" in parsed_response:
                results = parsed_response["results"]
            else:

                results = parsed_response

            for idx, result in enumerate(results, start=1):
                result["audit_id"] = idx

            filtered_ideas = []
            if isinstance(results, list):
                for item in results:

                    if isinstance(item, dict):

                        if "required_fields" in item and item.get("required_fields"):
                            filtered_ideas.append(item)
                    else:
                        print(
                            f"Warning: Skipping non-dict item: {item} (type: {type(item)})"
                        )
            else:
                print(f"Error: results is not a list, type: {type(results)}")
                print(f"Content: {results}")

            required_fields_ideas = self.extract_fields_info(filtered_ideas)
            print("association ideas: ")
            pprint(required_fields_ideas)

            return required_fields_ideas

        except json.JSONDecodeError as e:
            print(f"JSON 解析错误: {e}")
            print(f"原始响应: {ans}")
            return []
        except Exception as e:
            print(f"运行 chatbot 时出错: {e}")
            import traceback

            traceback.print_exc()
            return []
