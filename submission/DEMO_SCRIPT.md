# Sponsor a Stay walkthrough

Target length: 2 minutes 25 seconds. Record in English for the international judging panel. The existing `sponsor_a_stay_demo.mp4` is outdated and shows the former Support Us path; do not submit it. `local_review_preview.mp4` shows the refreshed local app and executed Notebook with an explicit local-review watermark; it is not a substitute for the final public walkthrough. Record the final version after the app and Kaggle Notebook have public URLs. Capture the working app, show the public Kaggle Notebook itself, and finish with the real project URL. Do not show account credentials, private profile data, or any real payment information.

## 0:00–0:15 — The problem and idea

**Screen:** App landing page and title.

**Narration:** “Sponsor a Stay helps a supporter turn a rescue profile into a simple, transparent care plan. A historical model can highlight patterns for a person to review, while the visitor chooses the budget and period.”

## 0:15–0:50 — Use the product

**Screen:** Select a cat profile; show its visible fields. Keep the default demo values or enter a fictional profile, then click Create care card.

**Narration:** “Every model input is visible. The score summarizes historical longer-stay patterns; the separate goal is just the daily budget times the planning days I choose. It is not the model's estimate of this animal's expenses, adoption date, or donation need.”

## 0:50–1:12 — Show both support paths

**Screen:** Show a sandbox pledge, click Record demo pledge, and point out the simulated label. Then point to the PetFinder.my Medical Fund link without entering or implying payment.

**Narration:** “This pledge is a local simulation; the prototype collects no payment details and has raised no real funds. On PetFinder.my's Medical Fund page, a visitor can browse listed cases and donate to a case, or contribute to a shared fund allocated to listed pets awaiting urgent funding. PetFinder.my handles those gifts. They aren't linked to this fictional profile or counted as funds raised by our prototype.”

## 1:12–1:55 — Model evidence

**Screen:** Public Kaggle Notebook: dataset input, grouped split, OOF metrics table, baseline comparison, model export, and sample prediction.

**Narration:** “We trained on a separately disclosed public historical Malaysian dataset because the event does not provide labeled targets for this product. Nested validation holds out whole rescuers across three outer folds, and selects training length on separate inner groups. Out-of-fold QWK is 0.328, macro F1 is 0.277, and ordinal MAE is 0.962, compared with a group-aware majority baseline. The longer-stay ranking AUC is 0.690. This is a modest review signal, not an individual prognosis. The last class is censored at 100 days.”

## 1:55–2:15 — Trust and viability

**Screen:** Notebook limitations and the write-up cost section.

**Narration:** “We never query live PetFinder.my listings or services. Class scores cannot determine access to care. The judging preview uses a free Render service and a small local model with no separately billed inference API. Free hosting sleeps when idle and can reset simulated activity. An always-on 512-megabyte plan is listed at seven US dollars per month, or about seven dollars per thousand monthly users under our one-score-per-user assumption. Donations on the Medical Fund page go to PetFinder.my; we do not route or track them.”

## 2:15–2:25 — Close

**Screen:** Return to finished care card, show the project URL.

**Narration:** “Sponsor a Stay makes the next step visible while keeping the limits of the data, model, and money flow explicit.”

## Capture checklist

- Keep the finished video below three minutes; include captions or readable narration.
- Show the exact public project URL and working interaction.
- Show the Kaggle Notebook's real executed output, not only its source cells.
- Keep the sandbox-vs-real-support distinction visible while showing pledge controls.
- The existing `sponsor_a_stay_demo.mp4` and narration WAV predate the Medical Fund link and show the former Support Us path. The new local preview is watermarked and uses local pages. Re-record from the final public app and notebook URLs before publication.
- Confirm the Medical Fund URL and current event requirements before recording the final version.
