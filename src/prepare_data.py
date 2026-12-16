"""Step 1 - Data cleaning, merging, feature engineering, SQLite load.

Run:  python src/prepare_data.py
Output: data/processed/master.csv, data/processed/tourism.db
"""
from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data" / "raw", ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)


def load(name):
    if name == "Updated_Item.xlsx" and not (RAW / name).exists():
        name = "Item.xlsx"  # real dataset ships the item table under this name
    return pd.read_excel(RAW / name)


def strip_text(df):
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype("string").str.strip().replace({"nan": pd.NA, "-": pd.NA, "": pd.NA})
    return df


def main():
    tx, user, item = load("Transaction.xlsx"), load("User.xlsx"), load("Updated_Item.xlsx")
    typ, mode, cont = load("Type.xlsx"), load("Mode.xlsx"), load("Continent.xlsx")
    country, region, city = load("Country.xlsx"), load("Region.xlsx"), load("City.xlsx")
    log = []

    # ---- Known data issue: Item.xlsx stores AttractionCityId as 1/2/3, which point to unrelated
    # cities (Douala, N'Djamena...) in City.xlsx. The attractions are in Bali, Malang and Yogyakarta
    # (Indonesia) - CityIds 3013 / 3156 / 3296 in City.xlsx - so remap them.
    if set(item["AttractionCityId"].unique()) <= {1, 2, 3}:
        item["AttractionCityId"] = item["AttractionCityId"].map({1: 3013, 2: 3156, 3: 3296})
        log.append("Fixed AttractionCityId (1/2/3 -> Bali/Malang/Yogyakarta CityIds 3013/3156/3296)")

    # ---- Transaction cleaning
    n0 = len(tx)
    tx = tx.drop_duplicates(subset=[c for c in tx.columns if c != "TransactionId"] or None)
    tx = tx.drop_duplicates("TransactionId")
    log.append(f"Removed {n0 - len(tx)} duplicate transactions")
    bad = ~tx["Rating"].between(1, 5)  # NaN or outside 1-5
    log.append(f"Dropped {bad.sum()} rows with missing/out-of-range Rating")
    tx = tx[~bad].copy()
    tx["VisitYear"] = pd.to_numeric(tx["VisitYear"], errors="coerce")
    tx["VisitMonth"] = pd.to_numeric(tx["VisitMonth"], errors="coerce")
    tx = tx[tx["VisitMonth"].between(1, 12)].dropna(subset=["VisitYear", "VisitMode"])
    tx[["VisitYear", "VisitMonth", "VisitMode"]] = tx[["VisitYear", "VisitMonth", "VisitMode"]].astype(int)
    # standard date column
    tx["VisitDate"] = pd.to_datetime(dict(year=tx.VisitYear, month=tx.VisitMonth, day=1))

    # ---- Dimension cleaning (whitespace / casing discrepancies, e.g. city names)
    city = strip_text(city); city["CityName"] = city["CityName"].str.title()
    country, region, cont = strip_text(country), strip_text(region), strip_text(cont)
    item = strip_text(item); typ = strip_text(typ); mode = strip_text(mode)
    user = user.dropna(subset=["UserId"]).drop_duplicates("UserId")

    # ---- Join into a master table
    # Different names for city table cols avoid clashes: user city vs attraction city
    u = (user.merge(cont, on="ContinentId", how="left")
             .merge(region[["RegionId", "Region"]], on="RegionId", how="left")
             .merge(country, on="CountryId", how="left")
             .merge(city[["CityId", "CityName"]], on="CityId", how="left")
             .rename(columns={"CityName": "UserCity", "Country": "UserCountry",
                              "Region": "UserRegion", "Continent": "UserContinent"}))
    a = (item.merge(typ, on="AttractionTypeId", how="left")
             .merge(city.rename(columns={"CityId": "AttractionCityId", "CityName": "AttractionCity",
                                         "CountryId": "AttrCountryId"}),
                    on="AttractionCityId", how="left")
             .merge(country.rename(columns={"CountryId": "AttrCountryId", "Country": "AttractionCountry"}),
                    on="AttrCountryId", how="left"))
    tx = tx.rename(columns={"VisitMode": "VisitModeId"})
    m = (tx.merge(mode, on="VisitModeId", how="left")
           .merge(u, on="UserId", how="left")
           .merge(a, on="AttractionId", how="left"))
    m = m.dropna(subset=["VisitMode", "Attraction"])
    geo = ["UserContinent", "UserRegion", "UserCountry", "UserCity", "AttractionCity", "AttractionCountry"]
    n_missing = int(m[geo].isna().any(axis=1).sum())
    m[geo] = m[geo].astype("object").where(m[geo].notna(), "Unknown")  # '-' placeholders / missing ids
    log.append(f"Filled missing user geography with 'Unknown' in {n_missing} rows")
    log.append(f"Master table: {len(m)} rows x {m.shape[1]} cols")

    # ---- Feature engineering (all kept in master; leakage-safe versions built in train step)
    m["Season"] = m.VisitMonth.map(lambda x: "Winter" if x in (12, 1, 2) else "Spring" if x in (3, 4, 5)
                                   else "Summer" if x in (6, 7, 8) else "Autumn")
    m["IsDomestic"] = (m.UserCountry == m.AttractionCountry).astype(int)

    m.to_csv(PROC / "master.csv", index=False)
    with sqlite3.connect(PROC / "tourism.db") as con:
        for name, df in {"transactions": tx, "users": u, "attractions": a, "master": m}.items():
            df.to_sql(name, con, if_exists="replace", index=False)
    (PROC / "cleaning_log.txt").write_text("\n".join(log))
    print("\n".join(log))


if __name__ == "__main__":
    main()
