import cx_Oracle
import os
import pandas as pd
from typing import List, Dict


class SQLExecutor:
    def __init__(
        self,
        dataset: str = "",
        db_config: dict = None,
        queries: List[Dict] = None,
        review_result: List[Dict] = None,
        save_path: str = "",
    ):
        self.dataset = dataset
        self.queries = queries if queries is not None else []
        self.review_result = review_result if review_result is not None else []
        self.save_path = save_path

        user = db_config.get("user")
        password = db_config.get("password")
        host = db_config.get("host")
        service_name = db_config.get("service_name")
        conn_str = f"{user}/{password}@{host}/{service_name}"
        self.connection = cx_Oracle.connect(conn_str)
        self.connection.call_timeout = 5 * 60 * 1000

    def _save_results(self, results):
        """Save execution results to Excel files."""
        output_dir = self.save_path
        os.makedirs(output_dir, exist_ok=True)
        saved_files = []
        summary_data = []

        for result in results:
            audit_id = str(result.get("audit_id", "unknown"))
            level = result.get("level", "None")
            file_path = os.path.join(
                output_dir, f"{self.dataset}_{audit_id}_{level}.csv"
            )

            summary_row = {
                "audit_id": audit_id,
                "level": result.get("level", "None"),
                "ideas": result.get("ideas", "None"),
                "sql": result.get("sql", "None"),
                "valid": result.get("valid", False),
                "executed": result.get("executed", False),
                "success": result.get("success", False),
                "result_count": 0,
                "error": result.get("error"),
                "Anomaly_count": 0,
                "Precision": 0.0,
                "Recall": 0.0,
                "F1_Score": 0.0,
            }

            try:
                if result["success"]:
                    if isinstance(result["result"], list):
                        df = pd.DataFrame(result["result"])
                        df.to_csv(file_path, index=False)
                        summary_row["result_count"] = len(df)
                        summary_row["Anomaly_count"] = 0
                        summary_row["Precision"] = 0
                        summary_row["Recall"] = 0
                        summary_row["F1_Score"] = 0
                    elif (
                        isinstance(result["result"], dict)
                        and "rows_affected" in result["result"]
                    ):
                        df = pd.DataFrame(
                            [{"rows_affected": result["result"]["rows_affected"]}]
                        )
                        df.to_csv(file_path, index=False)
                        summary_row["result_count"] = result["result"]["rows_affected"]
                    else:
                        df = pd.DataFrame([{"result": str(result["result"])}])
                        df.to_csv(file_path, index=False)
                        summary_row["result_count"] = 1

                summary_data.append(summary_row)
                saved_files.append(file_path)
            except Exception as e:
                print(f"Error saving file {file_path}: {e}")

        summary_path = os.path.join(output_dir, f"{self.dataset}_summary.csv")
        pd.DataFrame(summary_data).to_csv(summary_path, index=False)
        saved_files.append(summary_path)

        return saved_files

    def execute(self):
        """Execute SQL queries and save results."""
        if len(self.queries) != len(self.review_result):
            raise ValueError("Length of queries and review_result must match.")

        results = []

        with self.connection.cursor() as cursor:
            for query, review in zip(self.queries, self.review_result):
                for level in ["strict", "moderate", "loose"]:
                    print(f"audit_id:{query.get('audit_id')} - {level}")
                    result = {
                        "audit_id": query.get("audit_id"),
                        "level": level,
                        "ideas": query.get("ideas"),
                        "sql": query.get("query").get(level),
                        "valid": review.get(level).get("valid", False),
                        "executed": False,
                        "success": False,
                        "result": None,
                        "error": review.get(level).get("error"),
                    }

                    if result["valid"] and result["sql"].strip():
                        try:
                            sql = result["sql"]

                            cursor.execute(sql)

                            result["executed"] = True

                            if cursor.description is not None:
                                columns = [col[0] for col in cursor.description]

                                batch_size = 10000
                                rows = cursor.fetchmany(batch_size)
                                all_rows = []
                                batch_num = 0

                                while rows:
                                    batch_num += 1

                                    for row in rows:
                                        all_rows.append(
                                            dict(
                                                zip(
                                                    columns,
                                                    [
                                                        (
                                                            item.isoformat()
                                                            if hasattr(
                                                                item, "isoformat"
                                                            )
                                                            else item
                                                        )
                                                        for item in row
                                                    ],
                                                )
                                            )
                                        )
                                    rows = cursor.fetchmany(batch_size)

                                print(f"Finished fetching, total rows: {len(all_rows)}")
                                result["result"] = all_rows
                            else:
                                self.connection.commit()
                                result["result"] = {"rows_affected": cursor.rowcount}

                            result["success"] = True

                        except cx_Oracle.Error as e:
                            self.connection.rollback()
                            (error,) = e.args
                            result["error"] = (
                                f"Connection failed: ORA-{error.code}: {error.message}"
                            )

                    print("-" * 80)
                    results.append(result)

        saved_files = self._save_results(results)

        return results
