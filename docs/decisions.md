# Decisions

Newest first. Each entry says what was chosen, why, and what it costs.

## The ball is chosen by looking at the whole clip

A detector sees one frame at a time, so it reports lookalikes such as the penalty spot and white boots, sometimes with more confidence than the ball. `choose_ball_path` uses what a single frame can't show: a real ball can't jump across the pitch. It finds the physically possible path with the highest total confidence, using dynamic programming. Gaps of up to 0.6 seconds are filled with a straight line and marked as filled in.

The cost is that the whole clip has to be read before the ball is known, so this can't run on a live stream, and the video is read twice. Movement is measured in the picture, not on the pitch, so a very fast camera move could look like an impossible jump.

## A second model finds the ball

The player model also has a "ball" class, but it missed most frames. roboflow/sports publishes another model trained only on the ball. It gets the frame at 1920 pixels wide instead of 1280, because the ball is only about 10 pixels wide to begin with. The cost is speed: about three times slower on a CPU than using the player model alone.

## Teams are split by shirt color, with k-means

roboflow/sports uses a neural network (SigLIP) to describe each player's picture before grouping. The typical color of the shirt is enough for the sample clip, needs no extra model, and is easy to explain and test. Each player gets one color for the whole clip, so one bad frame doesn't change their team. It will struggle when the two shirts have similar colors, or when a shirt is as green as the grass.

A goalkeeper's shirt matches neither team, so they join the team that stands closer to them on average. This is a rule of thumb, to be revisited once positions on the pitch are known.

## Tracking uses the ByteTrack built into Ultralytics

The plan was to use the one in `supervision`, but the current release (0.34) no longer includes it. Ultralytics runs detection and tracking in one call, so this also means one library fewer. The cost is that detection and tracking can't be swapped separately. `PersonTracker` in `tracking.py` is the seam if that is needed later.

## The pipeline depends on interfaces, not on YOLO

`analyze_video` accepts anything with a `track(frame)` method and anything with a `detect(frame)` method. Tests pass a fake with known answers, so they run in under a second with no model, GPU or download.

## Use a ready-made football model instead of training one

The model from [roboflow/sports](https://github.com/roboflow/sports) already separates players, goalkeepers, referees and the ball. The effort goes into the software around it.

Ultralytics YOLO is licensed under AGPL-3.0. That suits an open repository, but a closed commercial product would need a different model or a paid license.

## Models and videos stay out of git

They are large, and the clips are broadcast footage that isn't ours to republish. `football-analyzer download` fetches them into `data/`.
