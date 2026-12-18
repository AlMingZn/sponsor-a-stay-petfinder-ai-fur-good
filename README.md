# Sponsor a Stay · PetFinder.my AI Fur Good

**Sponsor a Stay** is a product prototype for turning an animal profile into a clear, editable care plan. A small CatBoost model ranks historical longer-stay patterns to prompt human review; a visitor then chooses an illustrative budget and period. Per-profile pledges are explicitly labelled as sandbox simulations. The official PetFinder.my Medical Fund page lets visitors browse listed cases and donate to a case, or contribute to a shared fund allocated to cases awaiting support. A donation is handled by PetFinder.my and is never linked to the fictional or test profile selected in this prototype. The app does not collect payment credentials or claim the model predicts donations or changes adoption outcomes.

## Try it

Python 3.12 is recommended. From this folder:

    python -m venv .venv
    .venv\Scripts\Activate.ps1
    # On macOS/Linux: source .venv/bin/activate
    python -m pip install -r requirements.txt
    python app.py

Open http://127.0.0.1:8765. The included model and lookup tables are sufficient to run the demo. Sandbox pledges are written to runtime_data/demo_events.jsonl on the machine running the app; profile details are not stored. Set HOST and PORT environment variables for container hosting. See Dockerfile.

## Model and evaluation

Training uses the external Kaggle dataset [datuman/petfinder-adoption-tabular-only-tables](https://www.kaggle.com/datasets/datuman/petfinder-adoption-tabular-only-tables), whose dataset metadata identifies the files as CC0-1.0. It contains 14,993 historical Malaysian listings. It is a proxy training dataset, not data supplied as a labeled training set for this hackathon. The event's attached 3,972-row test table was inspected only for provenance; it was not used to fit or validate the model.

Evaluation uses nested grouped validation: each of three shuffled outer StratifiedGroupKFold folds (seed 42) holds out whole RescuerID groups. CatBoost iteration count is selected with early stopping on one group-disjoint inner split, then the model is refit on the complete outer training partition before scoring its untouched outer fold. Combined outer out-of-fold scores are accuracy **0.389**, macro F1 **0.277**, quadratic weighted kappa **0.328**, and ordinal MAE **0.962**. A fold-specific majority-class baseline scores 0.280 accuracy, 0.087 macro F1, 0.000 QWK, and 1.484 ordinal MAE. For the limited ranking task AdoptionSpeed >= 3, OOF ROC AUC is **0.690**, average precision **0.682**, and Brier score **0.223** at 0.497 prevalence; the highest-scored decile has a 0.798 positive rate (1.60x the base rate). These metrics support only a modest historical ranking signal. The model misses the rare class 0 in argmax predictions and has weak recall for class 3; it is unsuitable for individual prognosis or eligibility decisions.

AdoptionSpeed is a five-level historical target. Class 4 means no adoption was recorded within 100 days; it is right-censored, not evidence the animal was never adopted. Scores are not calibrated individual risk estimates. The app supports human review and must never be used to withhold care.

To reproduce training and grouped validation, supply the source dataset locally with train.csv and the three lookup CSV files under data/petfinder-tabular/, then run:

    python -m pip install -r requirements-train.txt
    python train_model.py

The notebook loads the same public source as an attached Kaggle Notebook input, performs the complete grouped validation, fits the final model, and exports artifacts. No live PetFinder.my listing or service is queried by the app or notebook.

## Public entry materials

- Notebook: [notebook/petfinder_ai_fur_good.ipynb](notebook/petfinder_ai_fur_good.ipynb)
- Judging write-up draft: [submission/WRITEUP.md](submission/WRITEUP.md)
- Walkthrough plan: [submission/DEMO_SCRIPT.md](submission/DEMO_SCRIPT.md)
- Data notes and provenance: [DATA_PROVENANCE.md](DATA_PROVENANCE.md)

Review assets prepared locally (these files are not yet public):

- [Write-up cover](submission/cover.png)
- [Current local walkthrough preview](submission/local_review_preview.mp4) (watermarked; not for submission)
- [Product landing screenshot](submission/sponsor_a_stay_landing.png)
- [Scored product screenshot](submission/sponsor_a_stay_scored.png)

The Notebook source now contains the corrected nested grouped validation. Its model-dependent cell outputs have been cleared and must be rerun before publication. The existing `sponsor_a_stay_demo.mp4` and `narration.wav` show the former Support Us path and must not be submitted. `local_review_preview.mp4` is an 86-second, watermarked local preview and is not the required public walkthrough. Record the final walkthrough from the public app and freshly executed Notebook before publication.

The organizer describes this as a Kaggle Writeup submission, not a conventional prediction-file leaderboard entry. One Writeup (up to 1,500 words) must include a cover, product screenshots, a YouTube walkthrough of no more than three minutes, a public end-to-end notebook attached under Project Files, and a live project link; public GitHub is required when code lives outside the notebook. The organizer's schedule, checked December 18, 2026, sets the entry deadline to February 21, 2027 and final materials deadline to February 28, 2027, both at 11:59 PM UTC. This folder and its review bundle are local preparation only; the public Notebook, project, repository, and walkthrough links must be added after those materials are published. See [DATA_PROVENANCE.md](DATA_PROVENANCE.md) for event details and the data-use boundary.

## Funding flow and operating estimate

At the current prototype stage, real funds raised through Sponsor a Stay are RM 0: pledges inside the demo are simulated. Visitors may independently open PetFinder.my's [Medical Fund](https://www.petfinder.my/medicalfund.htm) page, browse listed cases and donate to one, or contribute to the shared fund that is allocated to cases awaiting support. PetFinder.my handles those donations; they are not routed to the fictional or test profile in this app and are not counted as funds raised by Sponsor a Stay.

The deployment blueprint targets Render's free web-service plan, which has no direct service charge for this preview. Free instances can spin down after 15 minutes without traffic, take about a minute to wake, and lose local filesystem changes when they stop; the simulated pledge tally is therefore temporary. For an always-on 512 MB instance, Render currently lists a $7/month compute plan. At an assumed 1,000 monthly users and one score request each, that is about $7 per 1,000 users; model inference runs in the same service and uses no separately billed API. The estimate excludes optional domain or monitoring costs. If, hypothetically, 5% of 1,000 users each donated RM 20 on PetFinder.my's Medical Fund page, PetFinder.my would handle RM 1,000 before fees or allocation. This is not measured conversion or money raised by this project; current Sponsor a Stay funds remain RM 0. See Render's [free plan limitations](https://render.com/docs/free) and [compute pricing](https://render.com/pricing).

## License

The project code is MIT licensed; see [LICENSE](LICENSE). Project documentation is licensed CC BY 4.0; see [DOCUMENTATION-LICENSE.md](DOCUMENTATION-LICENSE.md). The model uses a separately licensed public dataset identified as CC0-1.0 in its Kaggle metadata. See DATA_PROVENANCE.md before redistributing data or artifacts.
