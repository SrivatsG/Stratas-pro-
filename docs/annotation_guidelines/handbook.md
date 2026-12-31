# Annotation handbook

Version `handbook-0.1`, 12 November 2026. The version is stored with every correction, so a label can be traced to the rules it was made under.

**Status: provisional.** The shot definitions below are a starting draft written without a coach. A coach or qualified analyst must review them before labelling scales; expect changes, and bump the version when they happen.

## 1. Ground rules

1. Label what you can see. If the footage does not settle it, the answer is **unknown**. An honest "unknown" is worth more than a confident guess.
2. Do not use the score, the commentary or what "must have happened" to decide a label.
3. When two labels both seem right, pick the more specific one only if you would bet on it; otherwise unknown, and flag the clip as an example for this handbook.
4. Never label the frozen gold set while looking at model output.

## 2. Court landmarks

Twelve landmarks, always in this order. "Near" is the baseline closest to the camera; left and right are as seen in the image.

| # | Name | Where |
|---|---|---|
| 1, 2 | near_left_corner, near_right_corner | Outer corner of baseline and sideline |
| 3, 4 | far_left_corner, far_right_corner | Same, far end |
| 5, 6 | near_kitchen_left, near_kitchen_right | Where the near non-volley line meets each sideline |
| 7, 8 | far_kitchen_left, far_kitchen_right | Same, far side |
| 9 | near_centre_baseline | Where the centre line meets the near baseline |
| 10 | near_centre_kitchen | Where the centre line meets the near non-volley line |
| 11 | far_centre_kitchen | Same, far side |
| 12 | far_centre_baseline | Where the centre line meets the far baseline |

- Click the centre of the line intersection, at the outer edge of the court for corners.
- Hidden by a player but its position is obvious from the lines: mark it and tick "occluded". Outside the frame: leave it out.
- A corner outside the picture is marked "Not in the picture". Never click where it might be: one guessed corner bends the whole court.
- In the dashboard: Setup tab, Court calibration. Four landmarks fit a calibration; six or more give a measured quality. Aim for "good" (mean error up to 15 cm).

## 3. Players

- One box per player on court, head to feet, tight. Include the paddle only if it is against the body.
- Do not box spectators, officials, ball kids or players on other courts.
- A player keeps one identity for the whole clip, including after being hidden. In CVAT that is one track per player; use the "outside" flag while they are out of frame, and the "player" attribute to rejoin a split track.
- Partly hidden: box the visible part plus your best estimate of the hidden part, and tick "occluded".

## 4. Ball

- One point at the centre of the ball. Blurred into a streak: the centre of the streak.
- Hidden behind a player, paddle or the net but in play: "occluded" (no position needed).
- Out of the frame, or no ball in play: "outside".
- Label every frame of the clip. An unlabelled frame is treated as "not labelled", not as "no ball".

## 5. Rallies

- **Start**: the moment the server's paddle contacts the ball. If the contact is hidden, the first frame the ball is clearly moving off the paddle.
- **End**: the moment the ball is dead: second bounce, into the net and dropped, landing out, or play stopped. Not when the players relax.
- A serve fault is a rally of one shot.
- **Winner**: the team awarded the rally. Not visible or not clear: leave it "not recorded".
- **Ended by**: "winner" (the last hitter's shot was not returned and was in), "error" (the last hitter's shot went into the net or out), otherwise "unknown". Do not judge line calls from video; if the call itself is the question, use "unknown".

## 6. Shots

One shot event per paddle contact, at the frame of contact (or the first frame the ball leaves the paddle). The hitter is the player whose paddle it was; unclear between two players: leave the hitter empty.

| Class | Working definition |
|---|---|
| serve | The first shot of a rally |
| return | The receiving team's first shot |
| dink | A soft shot from near the kitchen line that lands in or near the opponents' kitchen |
| drop | A soft shot from mid-court or deeper, meant to land in the opponents' kitchen (the third-shot drop is the usual case) |
| drive | A hard, flat shot after the bounce |
| volley | A shot hit out of the air, other than an overhead; includes punch and block volleys at the kitchen line |
| lob | A high shot over the opponents |
| overhead | A shot hit downward from above the head, usually answering a lob |
| reset | A soft, defensive shot from under pressure that takes pace off and lands in the kitchen |
| unknown | Contact visible but the type cannot be told from this footage |

Known grey areas, to settle with a coach: a soft volley at the kitchen line (volley or dink?), a drop taken out of the air (drop or volley?), reset against drop when the hitter is in the transition zone, a "speed-up" (currently drive or volley by whether it bounced). Until settled: if it was hit out of the air, volley; otherwise use the class that describes the shot's intent only when the ball's flight makes the intent clear; else unknown.

In the dashboard, on a shot: choose a class to correct it, press ✓ to confirm the model's label, press ? for "cannot determine from this angle" (it becomes unknown and counts as reviewed), press × if there was no contact.

## 7. Quality checks

- **Calibration session**: before scaling, two people label the same three rallies independently and compare. Disagreements go into the grey-areas list above, with the clip.
- **Double labelling**: at least one match in five is labelled twice; a coach decides the disagreements. Report agreement per label type (rally boundaries within one second, shot class, hitter).
- **Gold set**: matches listed in `ml/datasets/gold.txt` are double-labelled and decided by a coach, then frozen. They are never used for training, threshold tuning or checkpoint selection; the training code refuses to read them.
- Track minutes of labelling per minute of video, and how often labels are reworked.

## 8. From labels to training data

- Boxes, ball points and court landmarks: label in CVAT, export "CVAT for video 1.1" or "CVAT for images 1.1", then `pbml import-cvat` (see [ml_training.md](../ml_training.md)). Label names must be exactly `player`, `ball` and the landmark names above.
- Rallies and shots: label in the dashboard's review workspace. Verified items are exported per match (`GET /api/v1/matches/{id}/labels`) in the format the training code reads, for workspaces that opted in.
- Sampling: sparse frames for court landmarks (the court does not move with a fixed camera); dense clips around contacts, bounces and fast exchanges for the ball; whole rallies for tracking. Oversample hard cases for training, but keep validation and test sets at their natural mix.
