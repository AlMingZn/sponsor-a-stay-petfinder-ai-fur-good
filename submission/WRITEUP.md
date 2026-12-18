# Sponsor a Stay: turn a rescue profile into a care plan

**Sponsor a Stay** is a small, usable fundraising concept for a familiar problem: people want to help an animal, but a profile rarely makes the next practical step clear. This prototype turns a reviewed pet profile into a care card with an editable daily budget and planning period. The goal is transparent arithmetic the visitor controls, not a model-generated claim about how much a pet needs.

The app lets a visitor review the profile inputs, see five historical adoption-speed scores, choose a care budget and time horizon, and create a planning goal. Any per-profile pledge is clearly marked as a sandbox simulation. It stores a simulated amount locally and never requests card details. A separate link opens PetFinder.my's Medical Fund page. Visitors can browse listed cases and donate to a case, or contribute to a shared fund allocated to cases awaiting support. PetFinder.my handles those donations; the app does not pass along its selected fictional or test profile or count the gift as money raised by Sponsor a Stay.

## Model and validation

The model is CatBoost multiclass classification over 19 profile attributes. Because the event supplies no labeled training target for this product, we use the public external dataset datuman/petfinder-adoption-tabular-only-tables (identified as CC0-1.0 in its Kaggle metadata): 14,993 historical Malaysian listings with the five-level AdoptionSpeed label. The event's 3,972-row test table was checked only for provenance and is excluded from model fitting and validation. The notebook is end-to-end: it loads the attached source, prepares lookup categories, trains grouped folds, reports metrics, fits a final model, and exports the demo artifacts.

We use nested grouped validation. Three shuffled outer StratifiedGroupKFold folds (seed 42) hold out every RescuerID group. Within each outer training partition, one group-disjoint inner split selects CatBoost's iteration count by early stopping; the model is then refit on the full outer training partition and scored on its untouched outer fold. Combined out-of-fold scores are accuracy 0.389, macro F1 0.277, quadratic weighted kappa 0.328, and ordinal MAE 0.962. A fold-specific majority-class baseline obtains 0.280 accuracy, 0.087 macro F1, 0.000 QWK, and 1.484 ordinal MAE. For the limited review-prioritization label AdoptionSpeed >= 3, OOF ROC AUC is 0.690, average precision 0.682, and Brier score 0.223 at prevalence 0.497; the highest-scored decile's observed rate is 0.798 (1.60x base rate). These results show modest historical ranking value, not individual-level certainty. Argmax predictions miss class 0 and class 3 recall is weak.

Class 4 is right-censored: it means no adoption was recorded within the historic 100-day window, not that an animal was never adopted. The app therefore describes the score as an uncalibrated historical pattern for human review. It cannot estimate donation propensity, identify a pet's fate, establish causal effects, determine a real care budget, or decide who receives help. No score should delay or deny care.

## User experience, impact, and money flow

The demo is mobile-friendly and works without an account. The visitor can see what fields feed the model, edit assumptions, and distinguish the planning goal from the score. A restrained three-step flow is: review the profile, set a budget, and choose a transparent support path. This makes the next action understandable without suggesting that a prediction creates an obligation.

At submission, actual funds collected through Sponsor a Stay are RM 0. Sandbox actions are not payments. A user can independently leave for PetFinder.my's [Medical Fund](https://www.petfinder.my/medicalfund.htm), browse listed cases and donate to one, or contribute to the shared fund that PetFinder.my allocates to cases awaiting support. Those donations are handled by PetFinder.my, not routed through this app, and are not attributed to the fictional or test profile selected here. The prototype does not verify a recipient, track allocation, or report PetFinder.my donations as its own fundraising.

**Illustrative monthly cost at 1,000 MAU:** assume one inference per monthly active user and a small container at RM 35/month plus RM 10/month for domain and basic monitoring. Estimated cost is RM 45/month, or RM 45 per 1,000 MAU. This is a planning assumption rather than a quote; the live hosting provider and bill remain unconfirmed. A separate hypothetical scenario of 5% of 1,000 users each making one RM 20 donation through PetFinder.my's Medical Fund would be RM 1,000 in donations handled by PetFinder.my before fees or allocation. It is not measured conversion, expected current revenue, or project funds. At today's prototype stage, Sponsor a Stay has raised RM 0.

## Deliverables

- Cover: [cover.png](cover.png)
- Product screenshots: [landing](sponsor_a_stay_landing.png) · [scored care card](sponsor_a_stay_scored.png)
- Notebook preview: [notebook_execution.html](notebook_execution.html) (stale; it must be regenerated from the corrected, freshly executed notebook before publication).
- `local_review_preview.mp4` is an 86-second local review preview with a visible watermark and local Notebook page. It is not the required public YouTube walkthrough. The older `sponsor_a_stay_demo.mp4` and narration WAV show the former Support Us path and are outdated; record the final walkthrough from the public app and Notebook URLs.
- Public end-to-end notebook: [PUBLIC KAGGLE NOTEBOOK URL]
- Live working project: [PUBLIC PROJECT URL]
- Walkthrough video, under three minutes: [YOUTUBE VIDEO URL]
- Source code, container build, and local run instructions: [GitHub repository](https://github.com/AlMingZn/sponsor-a-stay-petfinder-ai-fur-good)

This entry uses external historical data for model development and does not access PetFinder.my's live listings or app. It is intentionally a responsible product prototype, not a claim of production-ready payment infrastructure or a promised competition result.
