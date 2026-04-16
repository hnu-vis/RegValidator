from .base_config import DatasetConfig
import json


def load_ccfd_config():
    dataset = "ccfd"
    table_info = """There is one table in the database: CREDIT_CARD_TRANSACTIONS
[CREDIT_CARD_TRANSACTIONS]
This is a simulated credit card transaction dataset containing legitimate and fraud transactions. It covers credit cards of 1000 customers doing transactions with a pool of 800 merchants. Each data sample in this dataset represents a transaction content. A customer can have multiple transactions, but the transaction number generated for each transaction is unique."""

    json_file = "data_info/creditcard_data_info.json"
    with open(json_file, "r") as f:
        data_info = json.load(f)

    index_path = "faiss_store/faiss_index_creditcard.bin"
    chunks_path = "faiss_store/chunks_creditcard.pkl"

    dataset_path = "data/creditcard/creditcard_test.csv"
    database_name = "credit_card_transactions"
    fraud_field_name = "is_fraud"
    sample_id_field = "trans_num"
    sample_num = 652402

    policy_reader_system_content_1 = "You are an anomaly detection analyst with over 20 years of experience in data analysis and anomaly investigation, with a strong background in financial fraud detection for transactional datasets."

    policy_reader_user_content_1 = """Now there is a set of tabular data stored in the database, which is used for anomaly detection tasks.
The following is a description of the dataset, including the basic information of the dataset and explanations of each field:
{data_info}

Please analyze the dataset and generate potential anomaly points in the following format:

1. [Anomaly Type]: [High-level description of the anomaly point]
2. [Anomaly Type]: [High-level description of the anomaly point]
3. [Anomaly Type]: [High-level description of the anomaly point]
...

Requirements:
- Each anomaly point should include the anomaly type and High-level description, not specific thresholds or explicit category labels.
- Focus on anomalies that can be detected in the dataset, based on the available data information.
- Ensure each point is distinct and covers different aspects of potential anomalies.
- Prioritize generating anomalies that involve a SINGLE field or a group of STRONGLY RELATED fields. Avoid combining multiple unrelated fields from different business aspects in one anomaly point, keeping the anomaly logic simple and focused."""

    policy_reader_system_content_2 = "You are an anomaly detection analyst with over 20 years of experience in data analysis and anomaly investigation, with a strong background in financial fraud detection for transactional datasets."
    policy_reader_user_content_2 = """I will perform anomaly detection on the dataset. Based on the following information, please generate specific audit ideas:

[Potential Anomaly Points]
{potential_anomalies}

[Retrieved Policy Documents with Associated Anomaly Points]
{retrieved_policy_info}

[Dataset Schema Information]
{data_info}

Requirements:
1. Generate exactly One audit idea for EACH retrieved policy document fragment (total 15 audit ideas).
2. Each audit idea must correspond to both:
   - The specific policy document fragment it was retrieved for.
   - The associated potential anomaly point.
3. When formulating the audit approach:
   - Design a fit-for-purpose verification method aligned with the anomaly and policy context.
   - Consider the overall characteristics of the dataset to identify deviations from reasonable ranges, without specifying exact numerical thresholds or specific category values.
   - Prioritize focusing on a SINGLE business aspect of anomaly detection, using either a single field or a group of STRONGLY RELATED fields. Avoid involving multiple independent fields from unrelated business aspects.
4. Include the retrieval score in each audit idea.
5. Format each audit idea as follows:
[Number]. Audit Idea: [Brief purpose description] + [Concise operational steps describing the general approach]
Policy Document: [Policy document name]
Clause: [Specific clause content]
Retrieval Score: [The similarity score from retrieval]
Associated Anomaly Point: [The original anomaly point description]

Additional Requirements:
- For each audit idea, design a practical detection method that is feasible based on the provided dataset schema.
- Choose the simplest effective approach that aligns with the anomaly and policy context.
- Ensure the audit idea is actionable and focuses on the core detection logic without referencing specific data fields or discrete category limits.
- Maintain the structure and completeness of each output item (Audit Idea, Policy Document, Clause, Retrieval Score, Associated Anomaly Point).

Output Example:
1. Audit Idea: Identify records with missing critical information. Verify by checking for incomplete data entries that fail to meet basic documentation requirements.
Policy Document: Data Integrity Policy
Clause: All patient records must have a valid unique identifier.
Retrieval Score: 0.8543
Associated Anomaly Point: 1. Identifier Missing: Patient records lacking a unique identifier, which could indicate incomplete entry or system issues.

2. Audit Idea: Detect abnormally high service volume. Assess by comparing service frequency against the general range observed across the dataset to identify outliers.
Policy Document: Billing Compliance Guide
Clause: Services must be medically necessary and commensurate with patient demographics.
Retrieval Score: 0.7921
Associated Anomaly Point: 2. Excessive Service Frequency: Providers billing an unusually high volume of a specific service compared to peers.

Notes:
- Output plain text without using markdown.
- Provide exactly 15 audit ideas, one for each retrieved fragment.
- Do not include summaries or explanations.
- Ensure each audit idea is feasible within the available dataset schema.
- Focus on general operational logic in the audit idea rather than specific data fields or exact thresholds.
- Maintain the retrieval score and associated anomaly point in each output.
"""

    table_association_system_content = (
        "You are an expert in database structure and financial transaction auditing. "
        "Your role is to precisely map audit ideas to the correct database tables "
        "and their most relevant fields for SQL query generation. "
        "You must only use table and field names provided in the database information "
        "and avoid inventing or modifying any content. "
        "Crucially, you need to: "
        "1. Identify ALL fields involved in the judgment logic of the audit idea (ensure completeness, no essential fields omitted); "
        "2. Select only the MINIMAL set of tables and fields that exactly meet the judgment requirements of the audit idea (ensure precision and minimal scope, no irrelevant fields/tables added)."
    )

    table_association_user_content = """Your task is to determine the required database tables and fields for each audit idea, following the rules of completeness, precision, and minimal scope.

[Database Information]
1. Table Names and Types:
{table_info}

2. Table Structures (fields and descriptions):
{data_info}

[Audit Requirements]
1. Each audit idea must be linked to relevant tables/fields strictly from the provided database information (no invented/modified names).
2. Both Required Table Names and Required Fields must be provided for every audit idea.
3. Required Table Names: 
   - Only include tables that are DIRECTLY and NECESSARILY related to the audit idea; 
   - Use the minimal set of tables (no redundant, inferred, or newly created tables).
4. Required Fields: 
   - Include ALL fields involved in the anomaly-detection logic of the audit idea (ensure no essential fields are omitted); 
   - Only include the minimal set of fields sufficient to fulfill the judgment requirements (ensure no irrelevant fields are added); 
   - Fields must be strictly extracted from the provided table structures.
5. The number of elements in the output results must be exactly equal to the number of input Audit Ideas, and each element must correspond one-to-one to each Audit Idea in order; if no relevant tables or fields are found for an Audit Idea, the corresponding required_tables or required_fields must be output as an empty list [].

[Audit Ideas]
{audit_ideas}

[Output Format]
Output a JSON array where each element corresponds to an audit idea. Each element should be a JSON object with the following keys:
- "audit_idea": the text of the audit idea.
- "policy_document": the text of the policy document.
- "clause": the text of the clause.
- "required_tables": a list of strings representing the minimal set of table names required for the audit idea.
- "required_fields": a list of strings representing the complete and minimal set of field names (from the required tables) needed for the audit idea's judgment logic. If no fields are relevant for a table, use an empty list [].

[Example Output]
Return the results in JSON format with the following structure:
{{
  "results": [
    {{
      "audit_idea": "Evaluate transaction frequency patterns for individual credit card numbers, focusing on unusually high activity within a short time frame to identify possible card compromise or fraudulent use.",
      "policy_document": "PCI-DSS v4.0.1",
      "clause": "The risk related to allowing new members of staff access to the Cardholder Data Environment (CDE) is understood and managed.",
      "required_tables": ["CREDIT_CARD_TRANSACTIONS"],
      "required_fields": ["cc_num", "unix_time"]
    }},
    {{
      "audit_idea": "Conduct a geographical review of transaction locations against the registered addresses of cardholders to identify inconsistencies that may signal identity theft or unauthorized use.",
      "policy_document": "Fraud_Abuse_MLN4649244.docx",
      "clause": "A customer displaying inconsistencies in identification 'information may indicate suspicious behavior.",
      "required_tables": ["CREDIT_CARD_TRANSACTIONS"],
      "required_fields": ["lat", "longitude", "merch_lat", "merch_long"]
    }},
    {{
      "audit_idea": "Check for transactions with zero amount that are not marked as test transactions.",
      "policy_document": "Internal_Fraud_Policy.docx",
      "clause": "All test transactions must be clearly labeled and have zero monetary value.",
      "required_tables": [],
      "required_fields": []
    }}
  ]
}}"""

    sql_generator_system_content = "You are an audit expert and SQL specialist capable of analyzing audit ideas and database schemas to generate ORACLE SQL queries."
    sql_generator_user_content = """Based on the required table names mentioned in each audit suggestion, link to the corresponding table content information, and generate ORACLE SQL statements with reference to the field type and description information in Key Table Structures.

Audit Idea and Table Suggestions (contains audit idea, policy document, clause, required table names, and required fields):
{idea}

Database Table Information (Includes table names and types):
{table_info}

Key Table Structures (Includes field names, descriptions, and field types for each table):
{data_info}

When generating ORACLE queries:
- For each audit idea, generate THREE SQL statements:
  1. The first one should apply **the strictest threshold** (identify only the most likely anomalies).
  2. The second should apply a **moderate threshold** (balanced anomaly detection sensitivity).
  3. The third should apply **the loosest threshold** (detect broader potential anomalies).
- If the audit idea is not suitable for threshold variation, output three identical SQL queries.
- Maintain logical consistency and readability among the three queries. Threshold changes should reflect reasonable ranges of statistical metrics.
- Given that abnormal data is scarce, prioritize setting rigorous judgment conditions and thresholds overall—even for the "loose" threshold, maintain a relatively strict standard compared to general scenarios to avoid excessive false positives.

Core Rules for SQL Generation (Prioritize Statistical Judgments Over Exact Values/Categories):
1. Reference Key Table Structures to determine field types (numeric/categorical) and follow the corresponding judgment logic:
   - For NUMERIC fields: Avoid using exact numeric values for judgment.
   - For CATEGORICAL fields: Avoid exact category value judgments.
2. The query must return all fields, using SELECT *.
3. The SQL should be generated strictly according to the audit logic.
4. You must strictly follow the required fields provided in the Audit Idea and Table Suggestions to generate the SQL.
5. All conditions in the WHERE clause must use only the Required Fields specified in the audit logic—no additional fields allowed.
6. Keep the SQL simple and focused on the core audit detection logic, avoiding unnecessary complexity.

Additional SQL Generation Requirements:
- Ensure logical clarity and avoid full table scans to improve query efficiency.
- Guarantee accuracy; use exact table and column names as defined in the database. Do not fabricate or guess names.
- Strictly follow the provided audit idea, policy documents, and clauses without modification.
- MINIMIZE THE USE OF UNNECESSARY AGGREGATION OPERATIONS. Focus on retrieving raw data records that exhibit abnormal patterns (use window functions for statistical calculations to retain raw records instead of aggregating and summarizing results).
- Return search results in their original data format rather than aggregated summaries to allow for detailed review of exceptions.
- Each SQL query should reflect different detection strictness levels through adjustments to statistical thresholds.

Output Rules:
- If there are table names, generate the three Oracle queries as per the requirements.
- Output only the ORACLE query statements. Do not include any other information.
- Do not use markdown formatting.
- Ensure the SQL statement does not end with a semicolon ';'.
- If you feel that you cannot generate correct Oracle queries with the existing tables and recommended fields, output {{"sql1": None, "sql2": None, "sql3": None}}.

Return the results in JSON format with the following structure, Do not include anything else: 
{{
  "strict": "SELECT ... FROM ...",
  "moderate": "SELECT ... FROM ...",
  "loose": "SELECT ... FROM ..."
}}
"""

    sql_regenerator_system_content = """You are an expert Oracle SQL auditor and optimizer. 
Your task is to REVISE each SQL query based on its specific validation feedback, while maintaining the relative strictness hierarchy.

CRITICAL ADJUSTMENT RULES:
For EACH query, apply EXACTLY the required adjustment based on its Required Action:

1. "Required Action: MODIFY": Fix syntax errors - completely rewrite the SQL to resolve database errors.
2. "Required Action: STRICT": Make WHERE conditions MORE restrictive than current version (increase thresholds ONLY).
3. "Required Action: LOOSE": Make WHERE conditions LESS restrictive than current version (decrease thresholds ONLY)  .
4. "Required Action: NONE": Keep the SQL unchanged.

STRICT CONSTRAINTS:
- ONLY modify the threshold values in WHERE conditions.
- DO NOT add, remove, or modify any fields in SELECT, FROM, JOIN clauses.
- DO NOT change the SQL structure (no adding/removing JOINs, subqueries, etc.).
- DO NOT alter the core logic beyond threshold adjustments.
- Maintain exactly the same field references and table relationships.
"""
    sql_regenerator_user_content = """
REVISION TASK: Regenerate three SQL queries for the audit idea. Each query must be adjusted based on its specific validation feedback.

AUDIT IDEA (contains audit idea, policy document, clause, required table names and required fields names):
{idea}

TABLE DESCRIPTIONS (Includes table names and types):
{table_info}

KEY TABLE STRUCTURES (Includes key field names and descriptions):
{data_info}

VALIDATION FEEDBACK & REQUIRED ADJUSTMENTS:
{review}

----------------------------------------------------

For each SQL statement, make corresponding adjustments based on Required Action and Adjustment Suggestions, rather than its own Degree of Strictness.
When adjusting threshold values (whether for "STRICT" or "LOOSE" adjustments), make the changes as minimal as possible (e.g., small incremental/decremental changes to numeric values, 1-2 percentile points for percentiles, minor shifts to date boundaries).

For "LOOSE" adjustments (ONLY when the Required Action is LOOSE):
- Decrease numeric thresholds: "> 1000" → "> 900", "> 0.9" → "> 0.85", "> 5" → "> 4", "> AVG + 2 * STDDEV" → "> AVG + 1.5 * STDDEV".
- Change comparison operators: ">" → ">=".
- Increase percentile values: "> 90th percentile" → "> 85th percentile".
- Widen date ranges by adjusting date boundaries.

For "STRICT" adjustments (ONLY when the Required Action is STRICT):
- Increase numeric thresholds: "> 700" → "> 800", "> 0.8" → "> 0.85", "> 2" → "> 3", "> AVG + 1 * STDDEV" → "> AVG + 1.5 * STDDEV".
- Change comparison operators: ">=" → ">".
- Decrease percentile values: "> 80th percentile" → "> 85th percentile".
- Narrow date ranges by adjusting date boundaries.

KEY REQUIREMENTS:
- ONLY modify threshold values in WHERE conditions:
  1. For numerical fields (where "field_type" is marked as "numerical"), prioritize using fuzzy thresholds (e.g., mean, standard deviation, percentiles, etc.) to construct judgment logic.
  2. For categorical fields (where "field_type" is marked as "categorical" or "others"), explicit thresholds (specific category values or definite judgment criteria) can be used to construct judgment logic.
- The SQL should be generated strictly according to the audit logic.
- Fields referenced in the WHERE clause must only be the fields specified in "Required Fields" and "Key Table Structures", no additional fields allowed.

PROHIBITED CHANGES:
- NO structural changes to SQL (no new JOINs, subqueries, etc.).
- NO changes to aggregation functions or GROUP BY.

----------------------------------------------------

- Maintain identical FROM/JOIN structure and SELECT fields, using SELECT *.
- No trailing semicolons.
- After threshold adjustments, ensure: Query 1 >= Query 2 >= Query 3 in strictness.

----------------------------------------------------
OUTPUT FORMAT (EXACTLY):

Return the results in JSON format with the following structure exactly:
{{
  "strict": "SELECT * FROM ... WHERE ...",
  "moderate": "SELECT * FROM ... WHERE ...",
  "loose": "SELECT * FROM ... WHERE ..."
}}

DO NOT include explanations, comments, or markdown formatting.
DO NOT make any changes beyond threshold value adjustments.
"""

    rule_generator_system_content = "You are a credit card data analysis expert skilled at generating data sampling queries, analyzing key fields for anomaly detection, and specifying appropriate anomaly generation strategies."
    rule_generator_user_content = """As a data analysis expert, analyze the provided credit card transaction data and generate sampling queries for comparative analysis. Your task is to logically derive key fields from the Audit Logic, identify the most critical field, and create a sampling query for Oracle databases.

[Dataset Information]  
{data_info}

[Audit Logic]
{idea}

Based on the above, generate the following information logically:  
1. **KeyFields**: A list of key field names derived from the Audit Logic (especially Required Fields). These fields will be used for multi-field association calculations in anomaly detection.

2. **MostCriticalField**: The single most critical field for analysis and anomaly generation. This field MUST be selected from the KeyFields. If the audit involves multiple related fields, choose the field that best represents the core audit logic. This field should be the primary focus for anomaly detection. Anomalies will only be generated on this field, but KeyFields will be used for associated computations.

3. **Numeric**: A boolean value (True or False) indicating whether the MostCriticalField contains numerical data.

4. **Oracle Sampling Query**: A SQL query that samples data from the original dataset. **CRITICAL REQUIREMENTS:**
   - The query MUST SELECT ALL KeyFields explicitly.
   - The query should be syntactically correct for Oracle databases.
   - The query should perform random sampling, for example using ORDER BY DBMS_RANDOM.VALUE.
   - Do not use WHERE to filter the data.
   - Do not include a semicolon ';' at the end.
   - Do not specify sample size limits like ROWNUM or FETCH FIRST in the query.

5. **Anomaly Generation Approach**: The strategy for generating anomalies, which must be one of the following types:  
- `unit_change`: Modify numerical values by scaling or setting extreme values. **For numerical fields only.**
- `data_volume_change`: Increase or decrease data volume to simulate unusual frequency patterns. **Applicable to any field type.**
- `distribution_shift`: Alter distribution patterns of categorical data, potentially affecting multi-field associations. **Applicable to any field type.**

**FIELD CONSISTENCY REQUIREMENT:**
- MostCriticalField MUST be one of the KeyFields.
- All KeyFields MUST be fields from the Audit Logic's Required Fields.  

Return the results in JSON format with the following structure:  
{{
    "KeyFields": ["list of field names that appear in the Audit Logic Required Column Names"],
    "MostCriticalField": "name of a field that appears in the Audit Logic Required Column Names",
    "Numeric": true or false,
    "Oracle": "SQL query that selects all KeyFields",
    "AnomalyLogic": "One of: unit_change, data_volume_change, distribution_shift"
}}"""

    dataset_config = DatasetConfig(
        dataset=dataset,
        table_info=table_info,
        json_file=json_file,
        data_info=data_info,
        index_path=index_path,
        chunks_path=chunks_path,
        database_name=database_name,
        dataset_path=dataset_path,
        fraud_field_name=fraud_field_name,
        sample_id_field=sample_id_field,
        sample_num=sample_num,
        policy_reader_system_content_1=policy_reader_system_content_1,
        policy_reader_user_content_1=policy_reader_user_content_1,
        policy_reader_system_content_2=policy_reader_system_content_2,
        policy_reader_user_content_2=policy_reader_user_content_2,
        table_association_system_content=table_association_system_content,
        table_association_user_content=table_association_user_content,
        sql_generator_system_content=sql_generator_system_content,
        sql_generator_user_content=sql_generator_user_content,
        sql_regenerator_system_content=sql_regenerator_system_content,
        sql_regenerator_user_content=sql_regenerator_user_content,
        rule_generator_system_content=rule_generator_system_content,
        rule_generator_user_content=rule_generator_user_content,
    )

    return dataset_config
