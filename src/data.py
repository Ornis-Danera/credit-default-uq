# Tools we need
from pathlib import Path   # builds file locations that work on any computer
import pandas as pd        # handles tables of data (like Excel in Python)
import numpy as np         # handles numbers and random shuffling

# Find the data file, starting from where THIS script lives
# __file__ = this script (src/data.py)
# .parent.parent = go up two levels to the project folder
# then walk down into the data folder to the Excel file
DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data_default+of+credit+card+clients"
    / "default of credit card clients.xls"
)

def load():
    # Read the Excel file; skip the first row because it is just a banner
    # engine="calamine" is the newer reader for old .xls files (removes the warning)
    df = pd.read_excel(DATA_PATH, skiprows=1, engine="calamine")
    # Give the long label column a short name so the rest of the code can say "default"
    return df.rename(columns={"default payment next month": "default"})

def stratified_split(df, label="default", frac=0.8, seed=0):
    # label = the column we want to keep fair (default: yes/no)
    # frac  = share that goes to training (0.8 = 80%)
    # seed  = makes the shuffle repeatable, so you get the same split every run

    # Throw away rows where the label is missing, so none vanish silently
    df = df.dropna(subset=[label])

    # Create the shuffling machine, locked to our seed
    rng = np.random.default_rng(seed)

    # Two empty lists to collect the row numbers for train and test
    train_idx, test_idx = [], []

    # Go through each category one at a time (0 = no default, 1 = default)
    for v in df[label].unique():
        # Get the row numbers belonging to this category only
        # .copy() gives us our own array, because the original is read-only
        idx = df.index[df[label] == v].to_numpy().copy()

        # Shuffle those row numbers randomly
        rng.shuffle(idx)

        # Work out how many rows (80%) of this category go to training
        k = int(len(idx) * frac)

        # First 80% of the shuffled rows go to train, the rest go to test
        train_idx += list(idx[:k])
        test_idx += list(idx[k:])

    # Use the collected row numbers to pull out the real rows,
    # then shuffle so the 0s and 1s are mixed instead of grouped
    train = df.loc[train_idx].sample(frac=1, random_state=seed)
    test = df.loc[test_idx].sample(frac=1, random_state=seed)

    # Hand back both tables
    return train, test

# Everything below runs ONLY when you run this file directly,
# not when another file imports it
if __name__ == "__main__":
    df = load()                              # read and clean the data
    print(df.shape)                          # (rows, columns): expect (30000, 25)
    print(df.columns.tolist())               # check column names are correct
    print(df["default"].mean())              # share of defaulters: about 0.2212

    train, test = stratified_split(df)       # do the split
    print(len(train), len(test))             # sizes: expect 23999 and 6001
    print(train["default"].mean(), test["default"].mean())  # both should be about 0.2212