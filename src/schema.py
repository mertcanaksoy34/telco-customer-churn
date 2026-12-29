"""Category definitions shared by the CSV loader and the prediction API."""

from typing import Literal, get_args

YesNo = Literal["No", "Yes"]
Gender = Literal["Female", "Male"]
PhoneLines = Literal["No", "Yes", "No phone service"]
InternetPlan = Literal["DSL", "Fiber optic", "No"]
InternetAddon = Literal["No", "Yes", "No internet service"]
ContractType = Literal["Month-to-month", "One year", "Two year"]
PaymentType = Literal[
    "Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"
]

INTERNET_ADDONS = (
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
)

category_types = {
    "gender": Gender,
    "SeniorCitizen": Literal[0, 1],
    "Partner": YesNo,
    "Dependents": YesNo,
    "PhoneService": YesNo,
    "MultipleLines": PhoneLines,
    "InternetService": InternetPlan,
    **dict.fromkeys(INTERNET_ADDONS, InternetAddon),
    "Contract": ContractType,
    "PaperlessBilling": YesNo,
    "PaymentMethod": PaymentType,
}
CATEGORY_VALUES = {name: get_args(annotation) for name, annotation in category_types.items()}
