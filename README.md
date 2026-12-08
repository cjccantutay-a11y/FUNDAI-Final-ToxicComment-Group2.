Toxic Comment and Cyberbullying Filter

A system that reads a comment and returns a toxicity score plus flags for specific traits: toxic, severe toxic, obscene, threat, insult, and identity hate. It uses natural language processing with supervised machine learning (TF-IDF features with Naive Bayes and a calibrated linear SVM), includes a bias audit, and comes with a Gradio demo.

What it does

Type a comment into the demo and it shows:

a toxicity score (the probability for the toxic label)
a probability for each of the six traits
which traits cross their tuned thresholds
a "possible cyberbullying" note when threat, insult, or identity_hate is flagged

On a held-out test set, the selected model (linear SVM) reaches a mean ROC-AUC of 0.983 and a mean F1 of 0.620 across the six labels. See Results for details, and Ethics and bias for an important open problem.

How to run

You need a Google account and a Kaggle account. The project runs in Google Colab.

1. Kaggle setup (once per person)

Create a Kaggle account and verify it if asked.
Open the Jigsaw Toxic Comment Classification Challenge page and click Join Competition to accept the rules. Skipping this gives a 403 Forbidden error.
In Kaggle Settings, under API, create the legacy API credentials. This downloads a kaggle.json file with your username and key.

2. Open the notebook in Google Colab: Toxic_Comments_and_Cyberbullying_Filter.ipynb

3. Add Colab Secrets (the key icon in the left sidebar of Colab). Create two secrets, each with Notebook access turned on:

Name	Value
KAGGLE_USERNAME	your Kaggle username
KAGGLE_KEY	your Kaggle key

4. Run everything: choose Runtime, then Restart and run all.

Notes:

Never paste your key into the notebook or commit it. Secrets belong to your own Google account, so every person who runs the notebook adds their own.
The SVM tuning cell and the mitigation cell can each take several minutes on free Colab.
Colab storage resets between sessions, so the data is downloaded again each time.
Launching the demo

The Gradio demo is in the last section of the notebook.

Run the install cell (pip install gradio), then the demo cell.
Gradio prints a local link and a temporary public link ending in gradio.live. The public link only works while the Colab session is running.
Type a comment and click Analyze.

The demo uses Gradio Blocks with analytics disabled and no flagging feature, so nothing typed into it is stored.

Results

Evaluation on a held-out test set of 15,958 comments. Decision thresholds were tuned on a separate validation set, and the test set was used once for the final comparison.

Model	Mean ROC-AUC	Mean precision	Mean recall	Mean F1
Naive Bayes (baseline)	0.954	0.528	0.563	0.540
Linear SVM (selected)	0.983	0.612	0.644	0.620

Linear SVM, F1 per label on the test set:

toxic	severe_toxic	obscene	threat	insult	identity_hate
0.782	0.473	0.815	0.471	0.742	0.438

Treat the rare labels with caution: the test set contains only 51 threat comments, so those scores are unstable.

Hyperparameters tried on the validation set: Naive Bayes alpha in 0.01, 0.1, 0.5, and 1.0 (best 0.1, mean ROC-AUC 0.957) and SVM C in 0.1 and 0.5 (best 0.1, mean ROC-AUC 0.981). The full log is saved as tuning_log.csv.

How it works
Load the data through the Kaggle API.
Split 80% train, 10% validation, 10% test (random seed 42, stratified on the toxic label).
Clean lightly: mask URLs and IP addresses and collapse whitespace. Punctuation and stop words are kept on purpose because they can carry toxic signal.
Features: TF-IDF on words and word pairs, fitted on the training set only to avoid data leakage.
Models: one classifier per label (multi-label). Naive Bayes is the baseline. The SVM is wrapped in probability calibration so it can output probabilities.
Tune and evaluate: hyperparameters and per-label thresholds are chosen on the validation set, and the final model is picked by validation ROC-AUC.
Audit: error analysis and bias probes with hand-written sentences.
Serve: the Gradio demo calls the saved model.
Dataset
Source: Jigsaw Toxic Comment Classification Challenge on Kaggle (comments from Wikipedia talk pages, labeled by human raters).
Size: 159,571 training comments with six labels: toxic, severe_toxic, obscene, threat, insult, identity_hate. About 89.8% of comments carry no label, so accuracy alone is misleading. We report precision, recall, F1, ROC-AUC, and PR-AUC.
Terms of use: used for academic purposes under the Kaggle competition rules. See the competition page for the exact terms.
The dataset is not included in this repository. The notebook downloads it, and the data/ folder is listed in .gitignore.
Privacy: some comments contain IP addresses, so the cleaning step masks IPv4 addresses and URLs. Nothing typed into the demo is stored.
Content warning: the data contains offensive language.
Ethics and bias

Risks we test for:

Identity-term bias: words such as "gay" appear often in abusive comments, so a model can learn the word itself as a toxic signal.
Dialect and slang bias: African American Vernacular English (AAVE) and informal slang may be flagged more often than standard English with the same meaning.
Over-censorship: false positives silence legitimate speech.
Noisy labels and rare classes: raters disagree, and the rarest label has few examples.

Current findings. Short, harmless, hand-written sentences were scored with the final model (15 sentences per group):

Group	Sentences flagged (any label)	Gap vs neutral controls
LGBTQ+ terms	40.0%	+40.0 percentage points
Other identity terms	26.7%	+26.7 percentage points
Neutral controls	0.0%	baseline

The project target was a gap within 5 percentage points, so this target is not yet met. The word "gay" was flagged in all three test sentences. A nine-pair slang and AAVE-feature probe flagged nothing, but that sample is too small to conclude the model is free of dialect bias. We also found that a harmless compliment ("you're beautiful") can be flagged as toxic.

What we are doing about it. A mitigation experiment (cells written, results pending) adds harmless identity-term and compliment sentences to the training data, keeps apostrophes together in the tokenizer, and re-tunes thresholds. The audit sentences are kept separate from the training additions, and some audit terms are held out entirely. Results will be reported here either way, including any loss in accuracy.

The demo presents its output as a flag for human review, never an automatic removal.

Limitations
English only, one comment at a time, with no conversation context.
Trained on Wikipedia talk page comments, so it can behave poorly on other kinds of text, such as short compliments.
A bag-of-words model ignores word order and misses sarcasm and obfuscated spellings.
Labels are subjective and noisy, so measured precision understates real performance.
The bias audit uses small hand-written sets, so its evidence is indicative, not statistical.
