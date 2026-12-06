
import pandas as pd
from pathlib import Path
from scipy.io import arff

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "Training Dataset.arff"

data, metadata = arff.loadarff(DATASET_PATH)
df = pd.DataFrame(data)

df = df.apply(
    lambda col: col.map(
        lambda x: int(x.decode("utf-8"))
        if isinstance(x, bytes) else int(x)
    )
)

features = [
    "having_IP_Address",
    "URL_Length",
    "Shortining_Service",
    "having_At_Symbol",
    "double_slash_redirecting",
    "Prefix_Suffix",
    "having_Sub_Domain",
    "port",
    "HTTPS_token",
    "Abnormal_URL"
]

for feature in features:
    print("\n", feature)
    print(df.groupby(["Result", feature]).size())

print("\nFeature inspection completed!")
