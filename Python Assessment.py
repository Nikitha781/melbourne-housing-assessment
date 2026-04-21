import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

#  Load Data
df = pd.read_excel("assessment_melb.xlsx")
df["Date"] = pd.to_datetime(df["Date"], unit="D", origin="1899-12-30")


# TASK 1: DATA QUALITY MANAGEMENT



df["BuildingArea"] = df.groupby("Type")["BuildingArea"].transform(lambda x: x.fillna(x.median()))

df["YearBuilt"] = df.groupby("Suburb")["YearBuilt"].transform(lambda x: x.fillna(x.median()))
df["YearBuilt"].fillna(df["YearBuilt"].median(), inplace=True)

df["Car"] = df.groupby("Type")["Car"].transform(lambda x: x.fillna(x.mode()[0] if not x.mode().empty else 0))

df["CouncilArea"].fillna("Unknown", inplace=True)

df.loc[(df["Landsize"] == 0) & df["Type"].isin(["h", "t"]), "Landsize"] = np.nan
df["Landsize"] = df.groupby("Suburb")["Landsize"].transform(lambda x: x.fillna(x.median()))
df["Landsize"].fillna(df["Landsize"].median(), inplace=True)

for col in ["Price", "Landsize", "BuildingArea"]:
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr = q3 - q1
    df[col] = df[col].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)




# TASK 2: FEATURE ENGINEERING — PROPERTY LEVEL


df["PricePerRoom"]    = df["Price"] / df["Rooms"].replace(0, 1)
df["PricePerLandSqm"] = df["Price"] / df["Landsize"].replace(0, np.nan)
df["PropertyAge"]     = (2017 - df["YearBuilt"]).clip(lower=0)  # current year = 2017




# TASK 3: FEATURE ENGINEERING — SUBURB LEVEL


suburb_agg = df.groupby("Suburb").agg(
    AvgPrice=("Price", "mean"),
    AvgBuildingArea=("BuildingArea", "mean"),
    TotalSales=("Price", "count")
).reset_index()

suburb_agg["AvgPriceToBuildingAreaRatio"] = (
    suburb_agg["AvgPrice"] / suburb_agg["AvgBuildingArea"].replace(0, np.nan)
).round(2)

#  Export 
with pd.ExcelWriter("melbourne_enriched.xlsx", engine="openpyxl") as writer:
    df.to_excel(writer, sheet_name="Property_Level", index=False)
    suburb_agg.to_excel(writer, sheet_name="Suburb_Level", index=False)

print("Done. Rows:", len(df), "| New columns: PricePerRoom, PricePerLandSqm, PropertyAge")
print("Suburb-level aggregation:", suburb_agg.shape)