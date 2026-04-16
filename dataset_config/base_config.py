class DatasetConfig:
    def __init__(
        self,
        dataset,
        table_info,
        json_file,
        data_info,
        index_path,
        chunks_path,
        database_name,
        dataset_path,
        fraud_field_name,
        sample_id_field,
        sample_num,
        policy_reader_system_content_1,
        policy_reader_user_content_1,
        policy_reader_system_content_2,
        policy_reader_user_content_2,
        table_association_system_content,
        table_association_user_content,
        sql_generator_system_content,
        sql_generator_user_content,
        sql_regenerator_system_content,
        sql_regenerator_user_content,
        rule_generator_system_content,
        rule_generator_user_content,
    ):
        super().__init__()

        self.dataset = dataset
        self.table_info = table_info

        self.json_file = json_file
        self.data_info = data_info

        self.index_path = index_path
        self.chunks_path = chunks_path

        self.database_name = database_name
        self.dataset_path = dataset_path
        self.fraud_field_name = fraud_field_name
        self.sample_id_field = sample_id_field
        self.sample_num = sample_num

        self.policy_reader_system_content_1 = policy_reader_system_content_1
        self.policy_reader_user_content_1 = policy_reader_user_content_1

        self.policy_reader_system_content_2 = policy_reader_system_content_2
        self.policy_reader_user_content_2 = policy_reader_user_content_2

        self.table_association_system_content = table_association_system_content
        self.table_association_user_content = table_association_user_content

        self.sql_generator_system_content = sql_generator_system_content
        self.sql_generator_user_content = sql_generator_user_content

        self.sql_regenerator_system_content = sql_regenerator_system_content
        self.sql_regenerator_user_content = sql_regenerator_user_content

        self.rule_generator_system_content = rule_generator_system_content
        self.rule_generator_user_content = rule_generator_user_content

    def get_messages(self, agent_type: str) -> list:
        if agent_type == "policy_reader_1":
            system_content = self.policy_reader_system_content_1
            user_content = self.policy_reader_user_content_1
        elif agent_type == "policy_reader_2":
            system_content = self.policy_reader_system_content_2
            user_content = self.policy_reader_user_content_2
        elif agent_type == "table_association":
            system_content = self.table_association_system_content
            user_content = self.table_association_user_content
        elif agent_type == "sql_generator":
            system_content = self.sql_generator_system_content
            user_content = self.sql_generator_user_content
        elif agent_type == "sql_regenerator":
            system_content = self.sql_regenerator_system_content
            user_content = self.sql_regenerator_user_content
        elif agent_type == "rule_generator":
            system_content = self.rule_generator_system_content
            user_content = self.rule_generator_user_content
        else:
            raise ValueError(f"未知的智能体类型: {agent_type}")

        return [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content},
        ]
