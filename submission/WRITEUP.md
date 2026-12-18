# Sponsor a Stay: turn a rescue profile into a care plan

**Sponsor a Stay** is a small, usable fundraising concept for a familiar problem: people want to help an animal, but a profile rarely makes the next practical step clear. This prototype turns a reviewed pet profile into a care card with an editable daily budget and planning period. The goal is transparent arithmetic the visitor controls, not a model-generated claim about how much a pet needs.

The app lets a visitor review the profile inputs, see five historical adoption-speed scores, choose a care budget and time horizon, and create a planning goal. Any per-profile pledge is clearly marked as a sandbox simulation. It stores a simulated amount locally and never requests card details. A separate link opens PetFinder.my's Medical Fund page. Visitors can browse listed cases and donate to a case, or contribute to a shared fund allocated to listed pets awaiting urgent funding. PetFinder.my handles those donations; the app does not pass along its selected fictional or test profile or count the gift as money raised by Sponsor a Stay.

## Model and validation

The model is CatBoost multiclass classification over 19 profile attributes. Because the event supplies no labeled training target for this product, we use the public external dataset datuman/petfinder-adoption-tabular-only-tables (identified as CC0-1.0 in its Kaggle metadata): 14,993 historical Malaysian listings with the five-level AdoptionSpeed label. The event's 3,972-row test table was checked only for provenance and is excluded from model fitting and validation. The notebook is end-to-end: it loads the attached source, prepares lookup categories, trains grouped folds, reports metrics, fits a final model, and exports the demo artifacts.

We use nested grouped validation. Three shuffled outer StratifiedGroupKFold folds (seed 42) hold out every RescuerID group. Within each outer training partition, one group-disjoint inner split selects CatBoost's iteration count by early stopping; the model is then refit on the full outer training partition and scored on its untouched outer fold. Combined out-of-fold scores are accuracy 0.389, macro F1 0.277, quadratic weighted kappa 0.328, and ordinal MAE 0.962. A fold-specific majority-class baseline obtains 0.280 accuracy, 0.087 macro F1, 0.000 QWK, and 1.484 ordinal MAE. For the limited review-prioritization label AdoptionSpeed >= 3, OOF ROC AUC is 0.690, average precision 0.682, and Brier score 0.223 at prevalence 0.497; the highest-scored decile's observed rate is 0.798 (1.60x base rate). These results show modest historical ranking value, not individual-level certainty. Argmax predictions miss class 0 and class 3 recall is weak.

Class 4 is right-censored: it means no adoption was recorded within the historic 100-day window, not that an animal was never adopted. The app therefore describes the score as an uncalibrated historical pattern for human review. It cannot estimate donation propensity, identify a pet's fate, establish causal effects, determine a real care budget, or decide who receives help. No score should delay or deny care.

## User experience, impact, and money flow

The demo is mobile-friendly and works without an account. The visitor can see what fields feed the model, edit assumptions, and distinguish the planning goal from the score. A restrained three-step flow is: review the profile, set a budget, and choose a transparent support path. This makes the next action understandable without suggesting that a prediction creates an obligation.

At submission, actual funds collected through Sponsor a Stay are RM 0. Sandbox actions are not payments. A user can independently leave for PetFinder.my's [Medical Fund](https://www.petfinder.my/medicalfund.htm), browse listed cases and donate to one, or contribute to the shared fund that PetFinder.my allocates to listed pets awaiting urgent funding. Those donations are handled by PetFinder.my, not routed through this app, and are not attributed to the fictional or test profile selected here. The prototype does not verify a recipient, track allocation, or report PetFinder.my donations as its own fundraising.

**Operating cost and funds:** the deployment blueprint targets Render's free web-service plan for the judging preview, at $0 direct service cost. Free instances can sleep after 15 minutes without traffic, take about a minute to wake, and lose local filesystem changes when they stop, so the simulated pledge tally is temporary. For an always-on 512 MB instance, Render lists $7/month. Assuming 1,000 monthly users and one score request per user, that is approximately $7 per 1,000 users; the model runs in the same service with no separate inference API. This excludes an optional custom domain or monitoring. Render's free-tier limits and [current compute pricing](https://render.com/pricing) are documented publicly. Sponsor a Stay has collected RM 0. As a separate hypothetical, if 5% of 1,000 users each chose to give RM 20 through PetFinder.my's Medical Fund, PetFinder.my would handle RM 1,000 before fees or allocation; this is neither a forecast nor project revenue.

## Deliverables

- Cover: [cover.png](cover.png)
- Product screenshots: [landing](sponsor_a_stay_landing.png) · [scored care card](sponsor_a_stay_scored.png)
- `local_review_preview.mp4` is an 86-second local review preview with a visible watermark and local Notebook page. It is not the required public YouTube walkthrough. The older `sponsor_a_stay_demo.mp4` and narration WAV show the former Support Us path and are outdated; record the final walkthrough from the public app and Notebook URLs.
- Public end-to-end notebook: [PUBLIC KAGGLE NOTEBOOK URL]
- Live working project: [PUBLIC PROJECT URL]
- Walkthrough video, under three minutes: [YOUTUBE VIDEO URL]
- Source code, container build, and local run instructions: [GitHub repository](https://github.com/AlMingZn/sponsor-a-stay-petfinder-ai-fur-good)

This entry uses external historical data for model development and does not access PetFinder.my's live listings or app. It is intentionally a responsible product prototype, not a claim of production-ready payment infrastructure or a promised competition result.
