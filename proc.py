import pandas as pd
data=pd.read_excel("D:\\10kcoders\\DA-II\\online_retail.xlsx")
# print(data.head())
# print(data.value_counts())
# print(data.columns)
print(data.info())
import pandas as pd

print(data.isnull().sum())

print(data.duplicated().sum())

data["InvoiceDate"] = pd.to_datetime(
    data["InvoiceDate"], errors="coerce"
)

data["Quantity"] = pd.to_numeric(
    data["Quantity"], errors="coerce"
)

data["UnitPrice"] = pd.to_numeric(
    data["Price"], errors="coerce"
)

print(data.isnull().sum())

data = data.dropna(subset=[
    "Invoice",
    "InvoiceDate",
    "Customer ID",
    "Quantity",
    "UnitPrice"
])

data = data.drop_duplicates()

data = data[
    (data["Quantity"] > 0) &
    (data["UnitPrice"] > 0)
].copy()

data["Sales"] = data["Quantity"] * data["UnitPrice"]

data["Revenue"] = data["Quantity"] * data["UnitPrice"]

customer_df = data.groupby("Customer ID").agg(
    Total_Spend=("Revenue", "sum"),
    Total_Orders=("Invoice", "nunique"),
    Last_Order_Date=("InvoiceDate", "max")
).reset_index()

customer_df["Average_Order_Value"] = (
    customer_df["Total_Spend"] / customer_df["Total_Orders"]
).round(2)

reference_date = data["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)

customer_df["Recency"] = (
    reference_date - customer_df["Last_Order_Date"].dt.normalize()
).dt.days

print(data.isnull().sum())
print(data.head())
print(customer_df.head())




from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

features = [
    "Total_Spend",
    "Total_Orders",
    "Average_Order_Value",
    "Recency"
]

X = customer_df[features].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

customer_df["ML_Cluster"] = model.fit_predict(X_scaled)

print("\nCustomer cluster assignments:")
print(customer_df.head(10))

print("\nNumber of customers in each cluster:")
print(customer_df["ML_Cluster"].value_counts().sort_index())

print("\nAverage behaviour of each cluster:")
print(customer_df.groupby("ML_Cluster")[features].mean().round(2))
customer_df["ML_Cluster"] = model.fit_predict(X_scaled)
customer_df["Recency"] = customer_df["Recency"]
customer_df.to_csv(r"D:\10kcoders\DA-II\customer_ml_output.csv", index=False)

customer_df.to_csv("customer_ml_output.csv", index=False)

print("\nML output saved successfully!")

print(customer_df.columns)
print(customer_df.head())
print(customer_df.isnull().sum())