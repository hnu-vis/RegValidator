import pandas as pd

# Load Train Dataset

Train = pd.read_csv("./data/healthcare/Train-1542865627584.csv")
Train_Beneficiarydata = pd.read_csv("./data/healthcare/Train_Beneficiarydata-1542865627584.csv")
Train_Inpatientdata = pd.read_csv("./data/healthcare/Train_Inpatientdata-1542865627584.csv")
Train_Outpatientdata = pd.read_csv("./data/healthcare/Train_Outpatientdata-1542865627584.csv")

Key_Column_To_Merge_Outpatient = Train_Outpatientdata.columns
print(Key_Column_To_Merge_Outpatient)

Key_Column_To_Merge_Inpatient = Train_Inpatientdata.columns
print(Key_Column_To_Merge_Inpatient)

# Lets make union of Inpatienta and outpatient data .
# We will use all keys in outpatient data as we want to make union and dont want duplicate columns from both tables.

Train_Allpatientdata = pd.merge(
    Train_Outpatientdata,
    Train_Inpatientdata,
    left_on=[
        "BeneID",
        "ClaimID",
        "ClaimStartDt",
        "ClaimEndDt",
        "Provider",
        "InscClaimAmtReimbursed",
        "AttendingPhysician",
        "OperatingPhysician",
        "OtherPhysician",
        "ClmDiagnosisCode_1",
        "ClmDiagnosisCode_2",
        "ClmDiagnosisCode_3",
        "ClmDiagnosisCode_4",
        "ClmDiagnosisCode_5",
        "ClmDiagnosisCode_6",
        "ClmDiagnosisCode_7",
        "ClmDiagnosisCode_8",
        "ClmDiagnosisCode_9",
        "ClmDiagnosisCode_10",
        "ClmProcedureCode_1",
        "ClmProcedureCode_2",
        "ClmProcedureCode_3",
        "ClmProcedureCode_4",
        "ClmProcedureCode_5",
        "ClmProcedureCode_6",
        "DeductibleAmtPaid",
        "ClmAdmitDiagnosisCode",
    ],
    right_on=[
        "BeneID",
        "ClaimID",
        "ClaimStartDt",
        "ClaimEndDt",
        "Provider",
        "InscClaimAmtReimbursed",
        "AttendingPhysician",
        "OperatingPhysician",
        "OtherPhysician",
        "ClmDiagnosisCode_1",
        "ClmDiagnosisCode_2",
        "ClmDiagnosisCode_3",
        "ClmDiagnosisCode_4",
        "ClmDiagnosisCode_5",
        "ClmDiagnosisCode_6",
        "ClmDiagnosisCode_7",
        "ClmDiagnosisCode_8",
        "ClmDiagnosisCode_9",
        "ClmDiagnosisCode_10",
        "ClmProcedureCode_1",
        "ClmProcedureCode_2",
        "ClmProcedureCode_3",
        "ClmProcedureCode_4",
        "ClmProcedureCode_5",
        "ClmProcedureCode_6",
        "DeductibleAmtPaid",
        "ClmAdmitDiagnosisCode",
    ],
    how="outer",
)

print("Train_Allpatientdata", Train_Allpatientdata.shape)

print(Train_Allpatientdata.head(4))

## Lets merge All patient data with beneficiary details data based on 'BeneID' as joining key for inner join
Train_AllPatientDetailsdata = pd.merge(
    Train_Allpatientdata,
    Train_Beneficiarydata,
    left_on="BeneID",
    right_on="BeneID",
    how="inner",
)

## Lets Print shape of data
print("Shape of All Patient Details Train : ", Train_AllPatientDetailsdata.shape)
Train_AllPatientDetailsdata.head()

# Lets merge patient data with fradulent providers details data with "Provider" as joining key for inner join

Train_ProviderWithPatientDetailsdata = pd.merge(
    Train_AllPatientDetailsdata, Train, on="Provider"
)

## Lets Print the shape of dataset
print(
    "Shape of Train Provider with Patient Details data :-",
    Train_ProviderWithPatientDetailsdata.shape,
)

# fraud_dict = {'Yes': 1, 'No': 0}

# Train_ProviderWithPatientDetailsdata["PotentialFraud"] = Train_ProviderWithPatientDetailsdata['PotentialFraud'].map(fraud_dict)

print(Train_ProviderWithPatientDetailsdata.head())

### Lets check missing value percentage in full datasets

## Lets Check dtypes of both the datasets
print(Train_ProviderWithPatientDetailsdata.dtypes)

Train_ProviderWithPatientDetailsdata.to_csv("./data/healthcare/healthcare.csv", index=False)
