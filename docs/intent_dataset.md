# SeniorCare intent datasets

`data/intent/golden_test.csv` is a 500-row synthetic held-out **service-area classification** set. It uses `TEST_ID,USER_INPUT,TARGET_INTENT`, with 50 examples per area. The 500 prompts are distinct but generated from reusable language patterns: they are a draft starting point for human review, not independently verified gold labels or a representative population sample. No real patient data is included.

| TARGET_INTENT | Responsible agent | Scope |
|---|---|---|
| HEALTHCARE_ACCESS | HealthcareAccessAgent | Doctor appointments and referrals |
| TRANSPORTATION | TransportationAgent | Medical and community rides |
| MEDICATION_PHARMACY | MedicationPharmacyAgent | Medication and pharmacy coordination |
| HOSPITAL_DISCHARGE | HomeSupportSafetyAgent | Discharge and follow-up tasks |
| MEALS_FOOD | MealsFoodAgent | Meals and food assistance |
| BENEFITS_FINANCIAL | HomeSupportSafetyAgent | Benefits and financial assistance |
| HOME_SUPPORT_SAFETY | HomeSupportSafetyAgent | Home support and safety |
| CAREGIVER_FAMILY | HomeSupportSafetyAgent | Caregiver and family coordination |
| SOCIAL_WELLBEING | SocialWellbeingAgent | Social connection and activities |
| CASE_STATUS_RISK | CaseStatusRiskAgent | Cases, reminders, and case risk |

These are area-level intents, not a list of actions the agents have verified permissions or tools to perform. The responsible-agent mappings come from the user's description. Labeling an input does not authorize a real-world action; identity, safety, approval, and tool checks remain the application's responsibility. The examples are single-area; mixed requests and ambiguous phrasing need a defined policy and human review.

## Training and evaluation

The earlier 18-row test set is preserved as `golden_test_legacy.csv`. The existing `train.csv`, `validation.csv`, and `notebooks/intent_classification_sft.ipynb` use that earlier nine-label **task-level** taxonomy; the notebook reads the legacy test set. They do not train the new ten-area classifier. The experiment below now derives training, validation, and test splits from the 500-row set. Review the labels and collect separate independent examples for a stronger evaluation. A check for exact duplicates cannot detect paraphrase leakage. The old Excel export is a snapshot of the legacy dataset, not the expanded CSV.

## Ten-area SFT experiment

`scripts/prepare_intent_data.py` turns the original 500-row source into `area_sft/{train,validation,test}.jsonl`. Each area has five consecutive subject blocks of ten authored variations; seed 42 assigns three blocks to training, one to validation and one to test. This avoids sharing the exact subject block between splits but does not eliminate shared templates or related concepts. The script assumes the original ordering and 50 rows per label; review it if the CSV is reordered or edited. These splits contain 300, 100, and 100 rows. Once the source set is used in training, it is no longer an independent golden test set; only the 100-row split is held out from this experiment. Preserve a separately collected, human-reviewed test set for meaningful generalization claims.
