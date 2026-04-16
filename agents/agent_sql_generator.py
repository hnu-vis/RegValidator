from dataset_config.base_config import DatasetConfig
from typing import List, Dict
from openai import OpenAI
import time
import json


class SQLGenerator:
    def __init__(
        self,
        review_result: List[Dict] = None,
        ideas: List = None,
        llm_config: dict = None,
        dataset_config: DatasetConfig = None,
    ):
        self.review_result = review_result if review_result is not None else []
        self.ideas = ideas
        self.llm_config = llm_config or {}
        self.dataset_config = dataset_config
        self.client = OpenAI(
            api_key=llm_config.get("api_key"), base_url=llm_config.get("base_url")
        )

    def run_chatbot(self):
        for idea in self.ideas:
            audit_id = idea["audit_id"]
            audit_idea = {
                "audit_idea": idea["audit_idea"],
                "policy_document": idea["policy_document"],
                "clause": idea["clause"],
                "required_tables": idea["required_tables"],
                "required_fields": idea["required_fields"],
            }

            print(f"{audit_id}. {audit_idea}")
            max_retries = 1
            retry_count = 0

            while retry_count <= max_retries:
                try:
                    messages = self.dataset_config.get_messages(
                        agent_type="sql_generator"
                    )
                    messages[1]["content"] = messages[1]["content"].format(
                        table_info=self.dataset_config.table_info,
                        data_info=idea["extracted_fields_info"],
                        idea=audit_idea,
                    )
                    response = self.client.chat.completions.create(
                        model=self.llm_config.get("model"),
                        messages=messages,
                        response_format={"type": "json_object"},
                        stream=False,
                        temperature=0.3,
                    )
                    break
                except (TimeoutError, Exception) as e:
                    retry_count += 1
                    if retry_count > max_retries:
                        raise e
                    else:
                        print(f"请求超时，第 {retry_count} 次重试...")
                        time.sleep(1)

            ans = response.choices[0].message.content.strip()
            print(ans)
            try:
                query = json.loads(ans)
                idea["query"] = query
            except Exception as e:
                idea["query"] = {}
                print(f"Failed to parse JSON from response: {ans} Error: {e}")
                continue

        print(self.ideas)
        return self.ideas

    def run_regen(self):
        if not self.review_result:
            return

        for i, idea in enumerate(self.ideas):
            audit_id = idea["audit_id"]
            audit_idea_json = {
                "audit_idea": idea["audit_idea"],
                "policy_document": idea["policy_document"],
                "clause": idea["clause"],
                "required_tables": idea["required_tables"],
                "required_fields": idea["required_fields"],
            }
            audit_idea = json.dumps(audit_idea_json, indent=4, sort_keys=False)

            current_review = []
            need_regen = False

            for level in ["strict", "moderate", "loose"]:
                review_info = self.review_result[i].get(level, {})
                current_review.append(
                    {
                        "strictness_level": level,
                        "original_sql": idea.get("query").get(level, ""),
                        "valid": review_info.get("valid", False),
                        "error": review_info.get("error", ""),
                        "next_op": review_info.get("next_op", "none"),
                    }
                )

                if not review_info.get("valid", False) or review_info.get(
                    "next_op"
                ) in ["strict", "loose"]:
                    need_regen = True

            if not need_regen:
                print(
                    f"审计思路 {audit_id} 的三条SQL都不需要调整，直接使用上一次的结果"
                )
                continue

            review = self._format_review_for_prompt(current_review)
            print(
                "================================================================================"
            )
            print(f"Review {audit_id}")
            print(f"{review}")
            print(
                "================================================================================"
            )

            max_retries = 1
            retry_count = 0

            while retry_count <= max_retries:
                try:
                    messages = self.dataset_config.get_messages(
                        agent_type="sql_regenerator"
                    )
                    messages[1]["content"] = messages[1]["content"].format(
                        table_info=self.dataset_config.table_info,
                        data_info=idea["extracted_fields_info"],
                        idea=audit_idea,
                        review=review,
                    )
                    print(messages[1]["content"])
                    response = self.client.chat.completions.create(
                        model=self.llm_config.get("model"),
                        messages=messages,
                        stream=False,
                        temperature=0.3,
                    )
                    break
                except (TimeoutError, Exception) as e:
                    retry_count += 1
                    if retry_count > max_retries:
                        raise e
                    else:
                        print(f"请求超时，第 {retry_count} 次重试...")
                        time.sleep(1)
            ans = response.choices[0].message.content.strip()
            print(ans)
            try:
                regen_query = json.loads(ans)
                idea["query"] = regen_query
            except Exception as e:
                print(f"Failed to parse JSON from response: {ans} Error: {e}")
                continue

        print(self.ideas)
        return self.ideas

    def _format_review_for_prompt(self, current_review):
        """Format review information with clear, concise adjustment instructions"""

        formatted_review = "QUERY FEEDBACK & REQUIRED ADJUSTMENTS:\n\n"

        for i, review_item in enumerate(current_review):
            level = review_item["strictness_level"]
            next_op = review_item.get("next_op", "none").lower()

            formatted_review += f"Query {i + 1} ({level}):\n"
            formatted_review += f"SQL: {review_item['original_sql']}\n"
            formatted_review += (
                f"Status: {'VALID' if review_item['valid'] else 'INVALID'}\n"
            )
            formatted_review += f"Action Required: {next_op.upper()}\n"

            if review_item["error"]:
                formatted_review += f"Reason: {review_item['error']}\n"

            if next_op == "loose":
                formatted_review += (
                    "→ MUST make conditions LESS restrictive than current version\n"
                )
            elif next_op == "strict":
                formatted_review += (
                    "→ MUST make conditions MORE restrictive than current version\n"
                )
            elif next_op == "modify":
                formatted_review += "→ MUST fix syntax errors completely\n"
            else:
                formatted_review += "→ No changes needed\n"

            formatted_review += "\n"

        formatted_review += (
            "KEY INSTRUCTIONS:\n"
            "• Adjust EACH query independently based on its required action\n"
            "• After adjustments, maintain: Query 1 (strictest) > Query 2 > Query 3 (loosest)\n"
            "• Make visible changes to WHERE clauses when adjustment is required\n"
            "• Current WHERE conditions are shown in the original SQLs above\n"
        )

        return formatted_review

    def _format_review_for_prompt(self, current_review):
        """Format review information with clear, concise adjustment instructions"""

        formatted_review = "QUERY FEEDBACK & REQUIRED ADJUSTMENTS:\n\n"

        for i, review_item in enumerate(current_review):
            level = review_item["strictness_level"]
            next_op = review_item.get("next_op", "none").lower()

            formatted_review += f"Query {i + 1} (Degree of Strictness: {level}):\n"
            formatted_review += f"SQL: {review_item['original_sql']}\n"
            formatted_review += (
                f"Status: {'VALID' if review_item['valid'] else 'INVALID'}\n"
            )
            formatted_review += f"Required Action: {next_op.upper()}\n"

            if review_item["error"]:
                formatted_review += f"Reason: {review_item['error']}\n"

            if next_op == "loose":
                formatted_review += "→ Adjustment Suggestions: MUST make conditions LESS restrictive than current version\n"
            elif next_op == "strict":
                formatted_review += "→ Adjustment Suggestions: MUST make conditions MORE restrictive than current version\n"
            elif next_op == "modify":
                formatted_review += (
                    "→ Adjustment Suggestions: MUST fix syntax errors completely\n"
                )
            else:
                formatted_review += "→ Adjustment Suggestions: No changes needed\n"

            formatted_review += "\n"

        formatted_review += (
            "KEY INSTRUCTIONS:\n"
            "• Adjust EACH query independently based on its Required Action and Adjustment Suggestions\n"
            "• After adjustments, maintain: Query 1 (strictest) >= Query 2 >= Query 3 (loosest)\n"
            "• Make visible changes to WHERE clauses when adjustment is required\n"
            "• Current WHERE conditions are shown in the original SQLs above\n"
        )

        return formatted_review
