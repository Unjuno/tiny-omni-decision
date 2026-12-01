# R2 AVSpeech decision-data screen — 2026-12-01

## Disposition

Do not admit AVSpeech as a multimodal Decision-quality dataset in its released
form. It is a potentially useful audiovisual speech-representation source, but
its published target is a single visible speaker's face point, not a supplied-
option decision, and the construction deliberately keeps one speaking person
visible/audible per clip. Consequently the labels do not establish that audio
adds information beyond video for the released task. No video/audio media,
annotation CSV, test split, model, feature, or prediction was accessed; no fit
or GPU work occurred.

This screen is limited to official publisher descriptions. It neither
reinterprets earlier AV experiments nor promotes any model.

## What the publisher establishes

The [AVSpeech project page](https://looking-to-listen.github.io/avspeech/)
describes 3–10 second YouTube segments where the audible soundtrack and only
visible face belong to one speaking person, with roughly 4,700 hours from
about 290,000 videos. The [download page](https://looking-to-listen.github.io/avspeech/download.html)
offers train/test annotation CSVs and defines each row as a YouTube ID, time
range, and normalized face-center point at the start of the segment. It states
that train and test speakers are disjoint and labels the data CC BY 4.0.

These facts are useful for a narrow speech-source localization task, but the
published contract has no candidate answers, no multi-speaker negative choice,
no transcript/semantic decision target, and no audio-specific evidence label.
Under the stated one-visible-speaker construction, a video-only face detector
can identify the only visible candidate. An audio ablation therefore cannot
test whether audio is necessary. Adding synthetic competing faces or a new
choice-generation rule would change the task and would need its own validated
labels and controls.

The official page lists annotation CSVs, not a licensed media archive. Although
it says “this data” is CC BY 4.0, it does not clarify the scope of that grant
over the underlying third-party YouTube recordings. No uploader-level rights
inventory, source-video retention authorization, or checkpoint-pretraining
overlap evidence was established here. Do not retrieve source media or treat
the metadata license as proof of video/audio rights.

## Adjacent AVA lead

Google's [AVA project page](https://research.google.com/ava/) describes
human-labeled AVA ActiveSpeaker data associating speech activity with visible
faces across approximately 39,000 face tracks, and AVA Speech labels over
approximately 46,000 audio segments. This target is closer to an audiovisual
decision than AVSpeech's single face point. The page describes AVA Actions as
annotations over movie clips, but the reviewed official material does not
establish rights to the underlying film media for this product-directed use,
nor a source-group manifest sufficient to freeze a disjoint evaluation.
Therefore AVA is a metadata-only lead, not an admitted source. No labels or
media were accessed.

## Data-quality conclusion and next gate

The next AV source must provide (or permit a validated construction of):

1. multiple plausible candidate sources per synchronized episode;
2. labels grounded in both the audio evidence and the visual candidates;
3. a reliable source/person/recording identity for group-disjoint splits;
4. rights that cover both media and annotations for the intended development;
5. enough untouched independent groups for a one-time evaluation.

Until those data gates pass, adding separate speech/action/prediction heads or
cross-attention would measure task construction and shortcuts more than
multimodal competence. Continue using existing frozen results as diagnostics;
do not retune exposed development cohorts.

## Access and integrity

This was a web-only metadata screen on 2026-12-01 using the official project
pages linked above. No dataset payload was requested or downloaded. No
validation/test/sealed labels, checkpoint, feature cache, or user data was
opened. No process, worktree, prior report, data, checkpoint, or run was
modified.
