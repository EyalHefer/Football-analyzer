# Decisions

Newest first. Each entry says what was chosen, why, and what it costs.

## Tracking uses the ByteTrack built into Ultralytics

The plan was to use the one in `supervision`, but the current release (0.34) no longer includes it. Ultralytics runs detection and tracking in one call, so this also means one library fewer. The cost is that detection and tracking can't be swapped separately. `Tracker` in `tracking.py` is the seam if that is needed later.

## The pipeline depends on a `Tracker` interface, not on YOLO

`annotate_video` accepts anything with a `track(frame)` method. Tests pass a fake with known answers, so they run in under a second with no model, GPU or download.

## Use a ready-made football model instead of training one

The model from [roboflow/sports](https://github.com/roboflow/sports) already separates players, goalkeepers, referees and the ball. The effort goes into the software around it.

Ultralytics YOLO is licensed under AGPL-3.0. That suits an open repository, but a closed commercial product would need a different model or a paid license.

## Models and videos stay out of git

They are large, and the clips are broadcast footage that isn't ours to republish. `football-analyzer download` fetches them into `data/`.
