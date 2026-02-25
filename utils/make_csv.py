import pandas as pd
import numpy as np
def make_csv(parcellation, save):
    resolution = 1.0 * 1.0 * 1.0
    csv_path = "level/Level5.txt"
    df = pd.read_table(csv_path, names=["number","region"]).astype("str").set_index("number")
    for i in range(170):
        i += 1
        volume = np.count_nonzero(parcellation==i) * resolution
        df.loc[str(i), save] = volume 
    df = df.set_index("region").T.reset_index().rename(columns={"index":"uid"})
    return df

def add_row_csv(data, parcellation, df, save):
    modality_dict = {"05":"FA", "06":"MD", "07":"e0", "08":"e1", "09":"e2"}
    modality = modality_dict[save[-6:-4]]
    csv_path = "level/Level5.txt"
    df2 = pd.read_table(csv_path, names=["number","region"]).astype("str").set_index("number")
    for i in range(170):
        i += 1
        img = data.get_fdata().astype(np.float32) * (parcellation==i)
        volume = np.count_nonzero(parcellation==i)
        if volume != 0:
            value = (np.sum(img) / volume)
        else:
            value = 0
        df2.loc[str(i), modality] = value
    df2 = df2.set_index("region").T.reset_index().rename(columns={"index":"uid"})
    df = pd.concat([df, df2])
    return df