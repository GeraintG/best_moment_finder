# Midterm report: Iterations 1-5 (draft)

Replaces "Baseline results" and "Results from at least 3 development iterations".
Covers work up to November 18. Figure placeholders are marked [Figure N].

---

## Iteration 1. Baselines: FFmpeg thumbnail and aesthetic-only ranking (October 6 to 25)

**What it is.** The proposal ended with an end-to-end pipeline that tracked the largest
person, sampled a candidate frame every 0.5 seconds and ranked candidates by the raw
Aesthetic Predictor V2.5 score of the whole frame. We keep it, together with a standard
automatic cover tool, as the two baselines that every run now exports next to its own
picks.

- **Baseline 1, FFmpeg thumbnail.** FFmpeg's thumbnail filter picks one representative
  frame from samples across the whole video. It has no notion of which person the user
  cares about.
- **Baseline 2, aesthetic-only ranking.** The candidate with the highest raw aesthetic
  score from the same candidate pool as our ranking, so it differs from our method only
  in how candidates are scored.

**Result.** Table 2 lists the runs of Baseline 2 from the proposal stage. On a
15-second single-person clip it produced 30 candidates and five picks, and the best was
frame 132 (5.50 s) with an aesthetic score of 5.887. On a 6.34-second crowded clip the
automatically chosen target (ID 3) disappeared after about 0.40 seconds, so only one
candidate and one image came out, while manually entering ID 6 gave nine candidates and
five images.

[Table 2: keep the existing table.]

On `test.mp4` (a handheld 21-second clip of a street performer, 629 frames at 30 fps,
720x1280), the two baselines show the weaknesses we address next (Figure 1). FFmpeg
picks frame 322 (10.73 s), a general view of the scene. The aesthetic-only ranking picks
frame 600 (20.00 s), which has the highest raw aesthetic score of the 63 candidates
(4.558) but shows the performer bent over with his face hidden. Whole-frame aesthetics
cannot tell whether the chosen person is clear, and the output depends on which track is
followed and how long it lasts.

[Figure 1. Baselines on test.mp4: FFmpeg thumbnail (frame 322) and aesthetic-only top
frame (frame 600). Files: output/test_moments_20261119_181232_378434/baselines/
ffmpeg_thumbnail/top_1.png and aesthetic_only/top_1.png.]

---

## Iteration 2. Subject-aware ranking and the Gradio app (October 26 to November 4)

**Problem.** In Iteration 1 a frame with an attractive scene could rank first even when
the tracked person was blurred, tiny or cut off at the edge of the frame.

**Change.** We added `target_metrics.py` with the sharpness, visibility and composition
scores and the percentile normalization described in the pipeline, four ranking presets,
unit tests for the metrics, and a first Gradio interface so a user can choose a preset
without the command line.

**Result.** Table 3 compares both rankings on the same pool of 63 candidates for the
performer (ID 1, visible in 628 of 629 frames) in `test.mp4`, with the Balanced preset
and a sample interval and minimum gap of 0.333 s. The aesthetic-only baseline picks frame
600, the highest raw aesthetic score, but the performer is bending over and moving, so
its subject sharpness is only 0.110. Our ranking picks frame 210, where the performer
stands facing the camera, with sharpness 0.661 and a total score of 0.865. Frame 600
drops to rank 13 of 63 (Figure 2). Both frames lie above the 95th aesthetic percentile,
so their normalized aesthetic score is the same (1.000) and the decision comes from the
subject scores. All six metric unit tests pass. We have not yet confirmed with users that
frame 210 is the preferred photo, so a blind preference test is part of the remaining
plan.

Table 3. Top frame from the same candidate pool (test.mp4, ID 1, Balanced preset).

| Method | Frame / time | Raw aesthetic | Sharpness | Visibility | Composition | Total | Rank |
|---|---|---|---|---|---|---|---|
| Subject-aware ranking | 210 / 7.00 s | 4.468 | 0.661 | 0.799 | 0.931 | 0.865 | 1 |
| Aesthetic-only baseline | 600 / 20.00 s | 4.558 | 0.110 | 0.831 | 0.849 | 0.700 | 13 |

[Figure 2. test.mp4: our top frame (210) and the aesthetic-only top frame (600), with the
target box. Files: output/test_moments_20261119_181232_378434/best_target/
01_frame_0000210.png and baselines/aesthetic_only/top_1.png.]

---

## Iteration 3. Subject preview, scene mode and exported baselines (November 16)

**Problem.** Typing a track ID, or relying on the largest-person rule, often follows the
wrong person or a short-lived track. Users who had no particular person in mind also had
no way to rank the whole scene.

**Change.** `subject_preview.py` now prescans the video and shows a card for each track,
with recommended tracks filtered by size and duration, and the analysis reuses the
prescan track of the chosen card. We added an Entire scene mode that ranks full frames
with fixed weights (0.70 aesthetic and 0.30 sharpness), and `baseline_exports.py`, which
saves both baselines into every output folder.

**Result.** The preview made it easy to pick a subject, but it also made tracking errors
visible. On `deltaforce.mp4` (398 frames, an edited trailer), the selected ID 3 had a box
in 140 frames and gave 13 candidates, from which five frames were exported with a 0.2 s
minimum gap. Looking at the candidates showed that ID 3 was not one person: frames 69 to
117 show a man in a blue uniform, frames 129 to 165 a woman in white and frames 177 to 213
a man in black (Figure 3). The trailer cuts between characters who stand in about the
same place, and the tracker (ByteTrack at this point) joined their boxes into one ID. The
top exported frame (153) shows the woman, not the person the user picked. This motivated
the tracker change in Iteration 4.

[Figure 3. deltaforce.mp4, November 16: the candidates of ID 3 in time order, covering
three different characters. Source: output/deltaforce_moments_20261116_202915_096117/
candidates_target/. Optional: a screenshot of the subject preview cards.]

---

## Iteration 4. BoT-SORT with ReID and a stronger detector (November 17)

**Problem.** ByteTrack matches detections by motion and box overlap alone, so a person who
is occluded or crosses someone else can lose the ID, and boxes of different people can be
joined, as in Iteration 3.

**Change.** We replaced ByteTrack with BoT-SORT, which adds camera-motion compensation
and appearance (ReID) matching, configured in `botsort_reid.yaml` with `track_buffer: 0`,
and moved the default detector from YOLO26n to YOLO26s. We also kept each video's
prescan results in a per-session cache and kept the aesthetic model loaded across runs,
so repeating a preview or an analysis skips both the scan and the model load.

**Result.** Table 4 lists the selected-subject runs of November 17. We inspected every
candidate of each run, and in all three videos the selected ID stayed on the same person
(Figure 4): the presenter in `top_gear.mp4` in all 29 candidates, the man in black in
`deltaforce.mp4` in all four and the woman in the car in `mercedes.mp4` in all three.

Table 4. Selected-subject runs of November 17.

| Video and selected ID | Processed frames | Frames with this ID | Candidates | Exported | Min gap |
|---|---|---|---|---|---|
| top_gear.mp4, ID 1 | 459 | 289 | 29 | 5 | 0.2 s |
| deltaforce.mp4, ID 20 | 398 | 40 | 4 | 2 | 0.5 s |
| mercedes.mp4, ID 78 | 867 | 16 | 3 | 3 | 0.2 s |

Table 5 compares the two trackers on `test.mp4` with the same detector (YOLO26s,
confidence 0.25). BoT-SORT kept the performer in one unbroken track of 629 frames, where
ByteTrack split him into four pieces. With `track_buffer: 0`, however, any frame in which
a person is not detected ends the track, so the seated audience in the background broke
into many short tracks: the number of IDs rose from 83 to 159, 132 of them shorter than
one second. For speed, on an RTX 3080 Ti laptop GPU with cached weights, tracking alone
took 18.4 s with BoT-SORT against 13.2 s with ByteTrack, and the full prescan of
`test.mp4` took about 22.5 s, followed by 7.6 s for scene analysis and 3.1 s for person
analysis of the first 2 seconds. The prescan is the highest cost.

Table 5. Tracker comparison on test.mp4 (629 frames).

| Measure | ByteTrack | BoT-SORT + ReID |
|---|---|---|
| Distinct track IDs | 83 | 159 |
| IDs shorter than 1 s | 60 | 132 |
| Performer's track | 626 frames in 4 pieces | 629 frames in 1 piece |
| Tracking time | 13.2 s | 18.4 s |

[Figure 4. November 17 runs: a few candidates of the selected ID in each video, all of
the same person. Sources: output/top_gear_moments_20261117_140929_067467/,
output/deltaforce_moments_20261117_232605_742254/,
output/mercedes_moments_20261117_140815_296002/ (candidates_target/).]

---

## Iteration 5. Re-entry compensation and multi-select (November 18)

**Problem.** A common way to film on a phone is to turn away from people for a few
seconds and then turn back. `class1080p.mp4` (237 frames at 30 fps, 1080x1920) is such a
clip: the camera shows students for about two seconds, turns to the lecturer and the
screen (about frames 60 to 130) and comes back. With `track_buffer: 0` every student got a
new ID after the turn, so the preview showed the same person several times. Raising
`track_buffer` keeps lost tracks, but they still did not match the returning students.
Inspecting the tracker state in Ultralytics 8.4.158 showed three causes: a lost track
kept moving at the speed it had when it left the frame, one extra prediction step after
the last detection shrank the box of a person leaving through a frame edge, and
camera-motion compensation kept shifting the lost box and accumulated drift. In each case
the lost box no longer overlapped the person when they came back.

**Change.** `human_detector.py` now patches the tracker at import time. When a track is
lost, its box returns to the last matched position, its velocities are set to zero and
camera-motion compensation is no longer applied to it, so a missing person is assumed to
stay where they were last seen. Tracks that are still matched behave exactly as before,
and the patch adds no computation. We raised `track_buffer` from 0 to 90 frames
(3 seconds at 30 fps). For cases the patch cannot fix, the preview now lets the user click
several cards and treat them as one person.

**Result.** Table 6 shows the ablation on `class1080p.mp4`. Raising `track_buffer` alone
removes most short tracks (38 to 21 IDs) but still gives the student in the grey jacket a
new ID after the camera turns back (ID 2 for frames 0 to 66, then ID 18 from frame 122).
With the patch he keeps ID 2 for frames 0 to 59 and 130 to 236, so both appearances
become one card (Figure 5). The patch also has costs. During the fast turn, where frames
are blurred, one ID moved from a student in the back row to the man in the light-blue
shirt, and the number of short tracks grew from 9 to 21: students who are partly hidden
while the camera is still moving reappear away from their frozen box.

Table 6. Re-entry ablation on class1080p.mp4.

| Tracker version | Distinct IDs | IDs shorter than 1 s | Grey-jacket student after the turn |
|---|---|---|---|
| BoT-SORT, track_buffer 0 | 38 | 29 | New ID |
| track_buffer 90 | 21 | 9 | New ID |
| track_buffer 90 + re-entry patch | 29 | 21 | Same ID |

On `test.mp4`, where nobody leaves the frame, `track_buffer: 90` reduces the IDs from 159
to 98, the patch adds five (103), and the performer keeps ID 1 throughout.

The patch helps unedited clips and hurts edited ones. In `deltaforce.mp4`, BoT-SORT with
`track_buffer: 0` ended the track at each cut, which is why the November 17 run stayed on
one person. With lost tracks kept for 3 seconds at their last position, a character who
appears in the same place after a cut is joined to the previous one again, as in
Iteration 3. In `top_gear.mp4`, which has four hard cuts, the tracker kept ID 1 across all
of them and mixed two presenters, because close-up boxes overlap heavily across a cut
(IoU between 0.32 and 0.87). The default ReID features did not help: their distance
across the two cuts that switch to a different person was 0.04 and 0.03, against 0.59 and
0.71 across the two cuts that keep the same person, so they respond to framing more than
to identity. We prototyped cut detection from frame differences, which found all four
cuts with no false cut on a one-shot clip, together with SigLIP-based regrouping of track
pieces. This slowed the prescan from 18.7 to 31.4 seconds on `top_gear.mp4` and from
44.4 to 73.6 seconds on `mercedes.mp4`. Because our users mostly film unedited clips, we
kept the re-entry patch, shipped multi-select and left cut handling for future work.

[Figure 5. class1080p.mp4: the grey-jacket student before (frame 29) and after (frame 175)
the camera turns away, labelled with his ID under track_buffer 90 (ID 2, then ID 18) and
with the re-entry patch (ID 2 both times). Blur faces or get consent before publishing.]
