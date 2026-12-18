# Data provenance and permitted use

Reviewed December 18, 2026. Do not use this project to scrape, query, or automate the PetFinder.my live listing site or app.

## Model training source

The model is trained on the external Kaggle dataset datuman/petfinder-adoption-tabular-only-tables (https://www.kaggle.com/datasets/datuman/petfinder-adoption-tabular-only-tables). The dataset metadata available locally identifies it as CC0-1.0. It includes 14,993 Malaysian historical listings, an AdoptionSpeed target, and lookup tables. Keep the original dataset identification and license with any use of the data. The data is a historical proxy for the product, not a labeled training set published for the AI Fur Good hackathon.

## Event data inspected

The current AI Fur Good Kaggle bundle's test table was fetched through the authenticated Kaggle CLI on December 17, 2026 into a separate local folder for provenance inspection. It was not used to fit the model, tune it, or calculate validation scores.

- Bundle path: petfinder-adoption-prediction/test/test.csv
- Downloaded size: 1,647,264 bytes
- Data rows: 3,972 (excluding the header)
- SHA-256: 49839d898e4b5db68bddf8d8876d29233eb0b10c5cc23963296d964f0ca17ac9
- Columns: Type, Name, Age, Breed1, Breed2, Gender, Color1, Color2, Color3, MaturitySize, FurLength, Vaccinated, Dewormed, Sterilized, Health, Quantity, Fee, State, RescuerID, VideoAmt, Description, PetID, PhotoAmt.

The bytes match a pre-existing local copy stored under the legacy PetFinder Adoption Prediction bundle path. Both listed manifests give the same path and size. The original download record for that older local file is unavailable, so this establishes equality between the two local copies, not an independent hash check against a fresh 2019 download. The event file appears to reuse the older test table; it is not a newly labeled target set or evidence of CSV leaderboard participation. No other event files were fetched for this check.

## Validation data boundary

All reported model metrics come from nested grouped out-of-fold predictions on the external proxy's train.csv. Three outer StratifiedGroupKFold splits hold out RescuerID groups; CatBoost iteration counts are selected with early stopping on one group-disjoint inner split within each outer training partition. Each outer model is refit on its full outer training partition and scored on the untouched outer fold. The event test table was not part of model fitting, iteration selection, or validation. The project does not access live PetFinder.my listings or services. The app's optional donation link opens PetFinder.my's Medical Fund page, where a visitor can browse listed cases and donate to a case, or contribute to a shared fund allocated to listed pets awaiting urgent funding. The link does not pass profile/model data, and a donation is not linked to the fictional or test profile shown in this prototype.

## Event and account notes

The last authenticated Kaggle CLI listing, dated December 18, 2026, reported `userHasEntered: true` for `petfinder-ai-fur-good`. This records that the account had entered at that time; it does not include the Rules text or a record of the acceptance action. The current shell has no Kaggle CLI or authentication configuration, so the account state cannot be refreshed here. The official organizer page describes a product hackathon submitted through one Kaggle Writeup of up to 1,500 words, with a cover image, product screenshots, a YouTube walkthrough of three minutes or less, a public end-to-end notebook attached under Project Files, and a live public project link. Code outside the notebook requires a public GitHub repository. It permits external, starter, or synthetic training data and prohibits scraping or querying PetFinder.my's live website or app. The listed entry deadline is February 21, 2027, and the final Writeup, attached notebook, and live demo deadline is February 28, 2027; both are 11:59 PM UTC. These dates and deliverables were checked against the organizer page on December 18, 2026.

The Kaggle Notebook API rejected a publish attempt with HTTP 403, including a retry without a competition source. Its response gives a generic access/rules suggestion, so it does not establish which permission caused the rejection. No public Notebook or Writeup was created by that attempt.

## Hosting estimate

The included `render.yaml` targets Render's free web-service plan for the judging preview. Render's official documentation, checked December 18, 2026, says each workspace receives 750 free instance-hours per calendar month, free services share that allowance, spin down after 15 minutes idle, take about a minute to start on the next request, and have an ephemeral filesystem. Bandwidth and build minutes also have included usage limits. Render lists its always-on 512 MB paid service at $7/month. This project's model runs inside the same service, so there is no separate inference API charge in this estimate. The $7 per 1,000 monthly users figure assumes one request per user, one service instance, and usage within included allowances; it excludes any optional domain or monitoring. See [Render Free](https://render.com/docs/free) and [Render pricing](https://render.com/pricing).

Sources: [PetFinder.my AI Fur Good event page](https://www.petfinder.my/AIFurGood), [PetFinder.my Medical Fund](https://www.petfinder.my/medicalfund.htm), [Kaggle event page](https://www.kaggle.com/competitions/petfinder-ai-fur-good), [legacy PetFinder Adoption Prediction competition](https://www.kaggle.com/competitions/petfinder-adoption-prediction), and the [external training dataset](https://www.kaggle.com/datasets/datuman/petfinder-adoption-tabular-only-tables).
