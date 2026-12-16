"""Generate SAMPLE data matching the real project's Excel schema.

Skip this script if you already have the real files: just drop them in data/raw/.
Expected files (same names/columns as the course dataset):
  Transaction.xlsx : TransactionId, UserId, VisitYear, VisitMonth, VisitMode, AttractionId, Rating
  User.xlsx        : UserId, ContinentId, RegionId, CountryId, CityId
  Updated_Item.xlsx: AttractionId, AttractionCityId, AttractionTypeId, Attraction, AttractionAddress
  Type.xlsx        : AttractionTypeId, AttractionType
  Mode.xlsx        : VisitModeId, VisitMode
  Continent.xlsx   : ContinentId, Continent
  Country.xlsx     : CountryId, Country
  Region.xlsx      : RegionId, Region, ContinentId
  City.xlsx        : CityId, CityName, CountryId
"""
from pathlib import Path
import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

continents = ["Asia", "Europe", "America", "Africa", "Australia & Oceania"]
regions = {  # region -> continent idx
    "South Asia": 0, "East Asia": 0, "Western Europe": 1, "Southern Europe": 1,
    "North America": 2, "South America": 2, "North Africa": 3, "Oceania": 4}
countries = {  # country -> region idx
    "India": 0, "Japan": 1, "China": 1, "France": 2, "Germany": 2, "Italy": 3,
    "Spain": 3, "USA": 4, "Canada": 4, "Brazil": 5, "Egypt": 6, "Australia": 7}
cities = {  # city -> country idx
    "Delhi": 0, "Mumbai": 0, "Tokyo": 1, "Osaka": 1, "Beijing": 2, "Paris": 3,
    "Berlin": 4, "Rome": 5, "Madrid": 6, "New York": 7, "Toronto": 8,
    "Rio": 9, "Cairo": 10, "Sydney": 11}
types = ["Beaches", "Ruins", "Museums", "Nature & Wildlife", "Religious Sites",
         "Historic Sites", "Amusement Parks", "Nightlife"]
modes = ["Business", "Family", "Couples", "Friends", "Solo"]

pd.DataFrame({"ContinentId": range(1, 6), "Continent": continents}).to_excel(RAW / "Continent.xlsx", index=False)
pd.DataFrame({"RegionId": range(1, len(regions) + 1), "Region": list(regions),
              "ContinentId": [v + 1 for v in regions.values()]}).to_excel(RAW / "Region.xlsx", index=False)
pd.DataFrame({"CountryId": range(1, len(countries) + 1), "Country": list(countries)}).to_excel(RAW / "Country.xlsx", index=False)
city_df = pd.DataFrame({"CityId": range(1, len(cities) + 1), "CityName": list(cities),
                        "CountryId": [v + 1 for v in cities.values()]})
city_df.to_excel(RAW / "City.xlsx", index=False)
pd.DataFrame({"AttractionTypeId": range(1, len(types) + 1), "AttractionType": types}).to_excel(RAW / "Type.xlsx", index=False)
pd.DataFrame({"VisitModeId": range(1, 6), "VisitMode": modes}).to_excel(RAW / "Mode.xlsx", index=False)

# Attractions: ~8 per city
items = []
for _, c in city_df.iterrows():
    for k in range(8):
        items.append({"AttractionId": len(items) + 1, "AttractionCityId": c.CityId,
                      "AttractionTypeId": int(rng.integers(1, len(types) + 1)),
                      "Attraction": f"{c.CityName} Attraction {k + 1}",
                      "AttractionAddress": f"{k + 1} Main St, {c.CityName}"})
item_df = pd.DataFrame(items)
item_df.to_excel(RAW / "Updated_Item.xlsx", index=False)
attr_quality = rng.normal(0, 0.5, len(item_df))  # latent quality per attraction

# Users
n_users = 1500
u_city = rng.integers(1, len(cities) + 1, n_users)
u = pd.DataFrame({"UserId": range(1, n_users + 1), "CityId": u_city})
u["CountryId"] = u.CityId.map(city_df.set_index("CityId").CountryId)
cid2reg = {i + 1: v + 1 for i, v in enumerate(countries.values())}
u["RegionId"] = u.CountryId.map(cid2reg)
rid2con = {i + 1: v + 1 for i, v in enumerate(regions.values())}
u["ContinentId"] = u.RegionId.map(rid2con)
u[["UserId", "ContinentId", "RegionId", "CountryId", "CityId"]].to_excel(RAW / "User.xlsx", index=False)

# Each user has a preferred mode (drives signal) and favourite attraction types
user_mode = rng.integers(1, 6, n_users)
user_pref_type = rng.integers(1, len(types) + 1, n_users)
rows = []
for uid in range(1, n_users + 1):
    for _ in range(int(rng.integers(3, 14))):
        aid = int(rng.integers(1, len(item_df) + 1))
        t = item_df.loc[aid - 1, "AttractionTypeId"]
        mode = user_mode[uid - 1] if rng.random() < 0.7 else int(rng.integers(1, 6))
        r = 3.5 + attr_quality[aid - 1] + (0.6 if t == user_pref_type[uid - 1] else 0) \
            + (0.2 if mode == 2 and t in (4, 7) else 0) + rng.normal(0, 0.6)
        rows.append({"UserId": uid, "VisitYear": int(rng.integers(2019, 2025)),
                     "VisitMonth": int(rng.integers(1, 13)), "VisitMode": mode,
                     "AttractionId": aid, "Rating": float(np.clip(round(r), 1, 5))})
tx = pd.DataFrame(rows)
tx.insert(0, "TransactionId", range(1, len(tx) + 1))
# inject realistic dirt for the cleaning step
tx.loc[tx.sample(40, random_state=1).index, "Rating"] = np.nan
tx.loc[tx.sample(10, random_state=2).index, "Rating"] = 9
tx = pd.concat([tx, tx.sample(25, random_state=3)])  # duplicates
tx.to_excel(RAW / "Transaction.xlsx", index=False)
print(f"Sample data written to {RAW}  ({len(tx)} transactions, {n_users} users, {len(item_df)} attractions)")
