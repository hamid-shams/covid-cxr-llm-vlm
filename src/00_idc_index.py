"""Index of chest radiograph series for the COVID-19-NY-SBU collection in the NCI Imaging Data Commons."""
from idc_index import IDCClient
from paths import IDC_INDEX

c = IDCClient()
print("IDC version:", c.get_idc_version())
d = c.index[c.index.collection_id == "covid_19_ny_sbu"]
print(d.shape, "series,", d.PatientID.nunique(), "patients")
x = d[d.Modality.isin(["CR", "DX"])]          # plain radiographs only
print(x.SeriesDescription.value_counts(dropna=False).head(20))
x.to_pickle(IDC_INDEX)
print("saved", IDC_INDEX)
