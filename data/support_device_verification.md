# Support-device screen and clinical verification

Population screened: the 203 ever-ventilated patients among the 955 with a usable admission radiograph.
(An endotracheal tube implies mechanical ventilation, so never-ventilated patients were not screened.
Their radiographs were therefore not checked for other support devices.)

| Step | Radiographs | Result |
|---|---|---|
| Initial AI-assisted screen (Claude, Anthropic) | 203 | 30 flagged for an endotracheal tube or other support device; 173 not flagged |
| Physician review of all flagged radiographs | 30 | 30 of 30 confirmed as meeting the exclusion criterion |
| Physician review of a random sample of unflagged radiographs | 30 of 173 | 30 of 30 confirmed as correctly retained (no missed device) |
| Not clinically verified | 143 unflagged | retained |

Observed agreement across clinically reviewed radiographs: 60 of 60.
The reviewing physician was aware of patients' outcomes (not outcome-blinded).
Because only a subset of retained radiographs was verified, the sensitivity and specificity of the screen cannot be estimated.

The per-patient record of the AI-assisted screen and the identities of the 30 sampled unflagged radiographs are not
included in this repository. `notebooks/04_support_device_review.ipynb` is the review interface that was prepared for
this step; its saved answer file holds only three entries and is not the record of the final decisions.
The 30 excluded patients are listed in `excluded_patients.csv`.
