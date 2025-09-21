import pandas as pd

# All products data, can be downloaded from: https://world.openfoodfacts.org/data
use = ["code", "nutriscore_grade", "image_url"]

print("Reading main products file...")
data = pd.read_csv("en.openfoodfacts.org.products.csv",
                   sep="\t",
                   dtype=str,
                   usecols=use,
                   low_memory=False,
                   on_bad_lines="warn",
                   nrows=5_000_000)

data.dropna(inplace=True)
data.drop_duplicates(inplace=True)

# Only use data with a,b,d,e scores
used_grades = ['a', 'b', 'd', 'e']
data = data[(data['nutriscore_grade'].isin(used_grades)) & \
            (~data["image_url"].str.contains("invalid"))]

# Sample 15k per grade group
def sample_per_grade(g):
    n = min(15_000, len(g))
    if len(g) < 15_000:
        print(f"Group {g} has only {n} samples")
    return g.sample(n=n, random_state=1, replace=False)

sampled = (
    data.groupby("nutriscore_grade", group_keys=False)
        .apply(sample_per_grade, include_groups=True)
        .reset_index(drop=True)
)

sampled.to_csv("image_urls.csv", index=False)