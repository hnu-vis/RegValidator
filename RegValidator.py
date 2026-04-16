from typing import TypedDict, Dict, List
from langgraph.graph import StateGraph, END
from agents.agent_policy_reader import (
    PolicyReader,
)
from agents.agent_table_association import (
    TableAssociation,
)
from agents.agent_rule_generation import RuleGeneration, batch_rule_generation
from agents.agent_sql_generator import (
    SQLGenerator,
)
from agents.agent_reviewer import Reviewer
from agents.agent_sql_executor import SQLExecutor
from RegValidator_evaluate import evaluate_calculate
from dataset_config.base_config import DatasetConfig
from dataset_config.healthcare_config import load_healthcare_config
from dataset_config.fdtd_config import load_fdtd_config
from dataset_config.ccfd_config import load_ccfd_config
import argparse
import datetime
import json
import os
from config import API_CONFIG, DB_CONFIG

class AuditState(TypedDict):
    dataset: str
    save_path: str
    audit_ideas: str
    ideas: List[str]
    review_result: List[Dict]
    decision: str
    query_result: str
    dicision_time: int
    db_config: Dict[str, str]
    llm_config: Dict[str, str]
    dataset_config: DatasetConfig
    rule_gen_all: List[RuleGeneration]


def policy_reader(state: AuditState) -> Dict:
    print("policy reader begin")
    llm_config = state.get("llm_config")
    dataset_config = state.get("dataset_config")
    reader = PolicyReader(llm_config=llm_config, dataset_config=dataset_config)
    responce = reader.run_chatbot()
    state["audit_ideas"] = responce
    print("policy reader end")

    return state


def table_association(state: AuditState) -> Dict:
    print("数据库关联")
    audit_ideas = state.get("audit_ideas")
    llm_config = state.get("llm_config")
    dataset_config = state.get("dataset_config")
    association = TableAssociation(
        audit_ideas=audit_ideas,
        llm_config=llm_config,
        dataset_config=dataset_config,
    )
    ideas = association.run_chatbot()
    state["ideas"] = ideas
    rule_gen_all = batch_rule_generation(
        ideas=ideas,
        llm_config=llm_config,
        dataset_config=dataset_config,
    )
    state["rule_gen_all"] = rule_gen_all
    print(state)
    return state


def sql_generator(state: AuditState) -> Dict:
    decision = state.get("decision")
    ideas = state.get("ideas")
    llm_config = state.get("llm_config")
    dataset_config = state.get("dataset_config")
    if decision == "generate":
        print("开始生成SQL查询")
        generator = SQLGenerator(
            ideas=ideas,
            llm_config=llm_config,
            dataset_config=dataset_config,
        )
        queries = generator.run_chatbot()
    elif decision == "regenerate":
        print("重新生成SQL查询")
        review_result = state.get("review_result")
        generator = SQLGenerator(
            review_result=review_result,
            ideas=ideas,
            llm_config=llm_config,
            dataset_config=dataset_config,
        )
        queries = generator.run_regen()
    state["ideas"] = queries

    return state


def reviewer(state: AuditState) -> Dict:
    print("SQL查询审核")
    queries = state.get("ideas")
    llm_config = state.get("llm_config")
    dataset_config = state.get("dataset_config")
    db_config = state.get("db_config")
    reviewer = Reviewer(
        db_config = db_config,
        queries=queries,
        llm_config=llm_config,
        dataset_config=dataset_config,
    )
    results = reviewer.check()

    state["review_result"] = results
    return state


def decider(state: AuditState) -> Dict:
    print("决策执行或重新生成")
    review_result = state.get("review_result")
    if review_result is None:
        decision = "generate"
        state["decision"] = decision
        return state
    sql_succeed = True
    for result in review_result:
        for level in ["strict", "moderate", "loose"]:
            res = result[level]
            if res["error"] is not None:
                sql_succeed = False
                break
    decision_time = state.get("dicision_time", 0) + 1
    state["dicision_time"] = decision_time
    print("regen_time:", state["dicision_time"])
    if state["dicision_time"] > 5:
        decision = "execute"
    else:
        decision = "execute" if sql_succeed else "regenerate"
    state["decision"] = decision

    save_path = state.get("save_path", ".")
    filename = f"{save_path}/audit_state_{decision_time}.json"

    try:

        state_copy = dict(state)

        keys_to_remove = [
            "llm_config",
            "dataset_config",
            "rule_gen_all",
        ]
        for key in keys_to_remove:
            if key in state_copy:
                del state_copy[key]

        with open(filename, "w", encoding="utf-8") as f:
            json.dump(state_copy, f, ensure_ascii=False, indent=2)
        print(f"状态已保存到文件: {filename}")
    except Exception as e:
        print(f"错误: {str(e)}")

    return state


def route_selector(state: AuditState):
    return state["decision"]


def sql_executor(state: AuditState) -> Dict:
    print("执行SQL查询并保存状态")
    try:
        print("执行SQL查询")
        dataset = state.get("dataset")
        db_config = state.get("db_config")
        review_result = state.get("review_result")
        queries = state.get("ideas")
        save_path = state.get("save_path", ".")
        executor = SQLExecutor(
            dataset = dataset,
            db_config = db_config,
            queries=queries,
            review_result=review_result,
            save_path=save_path,
        )
        excute_result = executor.execute()
    except Exception as e:
        print(f"错误: {str(e)}")
    return state


audit_graph = StateGraph(AuditState)
audit_graph.add_node("policy_reader", policy_reader)
audit_graph.add_node("table_association", table_association)
audit_graph.add_node("sql_generator", sql_generator)
audit_graph.add_node("reviewer", reviewer)
audit_graph.add_node("decider", decider)
audit_graph.add_node("sql_executor", sql_executor)


audit_graph.set_entry_point("policy_reader")
audit_graph.add_edge("policy_reader", "table_association")
audit_graph.add_edge("table_association", "sql_generator")
audit_graph.add_edge("sql_generator", "reviewer")
audit_graph.add_edge("reviewer", "decider")
audit_graph.add_conditional_edges(
    "decider",
    route_selector,
    {
        "execute": "sql_executor",
        "regenerate": "sql_generator",
        "generate": "sql_generator",
    },
)
audit_graph.add_edge("sql_executor", END)


compiled_audit_graph = audit_graph.compile()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        default="fdtd",
        choices=["fdtd", "ccfd", "healthcare"],
        help="Name of datasets",
    )
    args = parser.parse_args()

    llm_config = API_CONFIG.copy()
    db_config = DB_CONFIG.copy()

    dataset = args.dataset
    if dataset == "healthcare":
        dataset_config = load_healthcare_config()
    elif dataset == "fdtd":
        dataset_config = load_fdtd_config()
    else:
        dataset_config = load_ccfd_config()

    if dataset != dataset_config.dataset:
        raise ValueError("将要处理的数据集与导入的数据集配置不一致！")

    print(f"开始处理数据集：{dataset}")

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = f"./ai_audit_result/{dataset}_{timestamp}"
    os.makedirs(save_path, exist_ok=True)

    initial_state = {
        "dataset": dataset,
        "decision": "generate",
        "dicision_time": 0,
        "save_path": save_path,
        "llm_config": llm_config,
        "dataset_config": dataset_config,
        "db_config": db_config
    }
    result = compiled_audit_graph.invoke(initial_state)
    print(f"文件处理完成：{dataset}")

    rule_gen_all = result.get("rule_gen_all")
    ideas = result.get("ideas")

    print("[evaluate]")
    evaluate_calculate(
        ideas=ideas,
        save_path=save_path,
        dataset_path=dataset_config.dataset_path,
        fraud_field_name=dataset_config.fraud_field_name,
        sample_id_field=dataset_config.sample_id_field,
        rule_gen_all=rule_gen_all,
    )
