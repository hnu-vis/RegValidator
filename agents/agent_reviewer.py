from openai import OpenAI
import cx_Oracle
from typing import List, Dict
from dataset_config.base_config import DatasetConfig


class Reviewer:
    def __init__(
        self,
        db_config: dict = None,
        llm_config: dict = None,
        queries: List[Dict] = None,
        dataset_config: DatasetConfig = None,
    ):
        self.queries = queries if queries is not None else []
        self.llm_config = llm_config or {}
        self.dataset_config = dataset_config

        user = db_config.get("user")
        password = db_config.get("password")
        host = db_config.get("host")
        service_name = db_config.get("service_name")
        conn_str = f"{user}/{password}@{host}/{service_name}"
        self.connection = cx_Oracle.connect(conn_str)
        self.connection.call_timeout = 5 * 60 * 1000
        self.client = OpenAI(
            api_key=llm_config.get("api_key"), base_url=llm_config.get("base_url")
        )

    def validate_sql_queries(self, queries: List[Dict]) -> List[Dict]:
        """
        Validate the syntax correctness and result appropriateness of SQL statements.
        Returns a list of validation results with specific next operation guidance.
        """
        results = []

        try:
            cursor = self.connection.cursor()

            for idea in queries:
                result = {}
                audit_id = idea["audit_id"]
                for level_idx, level in enumerate(["strict", "moderate", "loose"]):
                    sql = idea["query"][level]
                    sample_num = self.dataset_config.sample_num
                    search_max_num = int(sample_num * (level_idx + 2) * 0.2)
                    search_min_num = int(sample_num * (level_idx + 1) * 0.01)

                    try:

                        count_sql = f"SELECT COUNT(*) FROM ({sql})"
                        cursor.execute(count_sql)
                        num_results = cursor.fetchone()[0]

                        if num_results == 0:
                            result[level] = {
                                "audit_id": audit_id,
                                "sql": sql,
                                "valid": True,
                                "error": "Query executed successfully but returned no results. Consider loosening WHERE conditions.",
                                "next_op": "loose",
                                "num_result": num_results,
                            }
                        elif num_results < search_min_num:
                            result[level] = {
                                "audit_id": audit_id,
                                "sql": sql,
                                "valid": True,
                                "error": f"Query returned {num_results} results (below threshold of {search_min_num}). Consider loosening WHERE conditions.",
                                "next_op": "loose",
                                "num_result": num_results,
                            }
                        elif num_results > search_max_num:
                            result[level] = {
                                "audit_id": audit_id,
                                "sql": sql,
                                "valid": True,
                                "error": f"Query returned {num_results} results (exceeding threshold of {search_max_num}). Consider tightening WHERE conditions.",
                                "next_op": "strict",
                                "num_result": num_results,
                            }
                        else:
                            result[level] = {
                                "audit_id": audit_id,
                                "sql": sql,
                                "valid": True,
                                "error": None,
                                "next_op": "none",
                                "num_result": num_results,
                            }

                    except cx_Oracle.DatabaseError as e:
                        (error,) = e.args
                        result[level] = {
                            "audit_id": audit_id,
                            "sql": sql,
                            "valid": False,
                            "error": f"Database Error ORA-{error.code}: {error.message}",
                            "next_op": "modify",
                            "num_result": 0,
                        }
                results.append(result)

        except cx_Oracle.DatabaseError as e:
            (error,) = e.args

            for idea in queries:
                result = {}
                audit_id = idea["audit_id"]
                for level in ["strict", "moderate", "loose"]:
                    result[level] = {
                        "audit_id": audit_id,
                        "sql": sql,
                        "valid": False,
                        "error": f"Connection failed: ORA-{error.code}: {error.message}",
                        "next_op": "modify",
                        "num_result": 0,
                    }
                results.append(result)

        finally:
            if self.connection:
                self.connection.close()

        return results

    def check(self):
        """
        Validate SQL queries and print results.
        """
        if not self.queries:
            print("No SQL queries found.")
            return

        results = self.validate_sql_queries(self.queries)

        for result in results:
            if result["strict"]["next_op"] == "none":
                if result["moderate"]["next_op"] == "none":
                    if (
                        result["moderate"]["num_result"]
                        < result["strict"]["num_result"]
                    ):
                        result["moderate"]["next_op"] = "loose"
            if result["moderate"]["next_op"] == "none":
                if result["loose"]["next_op"] == "none":
                    if result["loose"]["num_result"] < result["moderate"]["num_result"]:
                        result["loose"]["next_op"] = "loose"

        for result in results:
            if result["loose"]["next_op"] == "none":
                if result["moderate"]["next_op"] == "none":
                    if result["moderate"]["num_result"] > result["loose"]["num_result"]:
                        result["moderate"]["next_op"] = "strict"
            if result["moderate"]["next_op"] == "none":
                if result["strict"]["next_op"] == "none":
                    if (
                        result["strict"]["num_result"]
                        > result["moderate"]["num_result"]
                    ):
                        result["strict"]["next_op"] = "strict"

        print(results)

        print(f"Validation Results ({len(results)} queries):")
        print("-" * 60)
        for i, result in enumerate(results):
            for level in ["strict", "moderate", "loose"]:
                res = result[level]
                status = "Success" if res["valid"] else "Failed"
                print(f"Audit ID: {res['audit_id']} - {level} - Validation: {status}")
                if res["error"]:
                    print(f"Error: {res['error']}")
                if res["next_op"]:
                    print(f"Next Operation: {res['next_op']}")
                print("-" * 60)

        return results
