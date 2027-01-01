# Decisions

Newest first. Each entry says what was chosen, why, and what it costs.

## Opened space is measured against a defender who stayed

An area without defenders isn't always news: most of the pitch is empty. What matters is space that opened because someone left. So for each defender who moves at least 3 meters more than their team and ends up near an opponent, we ask which squares their team would still reach first if they had stayed. The ones an opponent now reaches first are the space they opened. "Stayed" means moving along with the average of their team, because a whole team that moves up the pitch isn't leaving anyone's place.

Only the largest connected piece behind the defender, on the side of their own goal, is shown, and only from 40 square meters and half a second. The numbers are our choice and decide how many cases are found. An opponent counts as running into the space if they run, are at most 10 meters away and get closer.

The cost is that this assumes the other players would have done the same if the defender had stayed, which nobody can know.

## A square belongs to whoever is nearest to it in 0.7 seconds

The simple way to divide the pitch is to give each square to the nearest player. That ignores that a running player can't turn around at once. So each player is first moved to where they will be in 0.7 seconds, a common estimate of the time to react, and then the nearest one gets the square. This predicted much better who would be nearest a second later (see `docs/plan.md`). A value of 1 second did slightly better, but was not chosen, because it would be tuned to the very question we tested with.

Full pitch control models also give a probability, and a top speed for each player. That needs settings we can't check with one clip. Instead, a square is shown as contested when the two teams are within 2 meters of each other.

A player's own space counts only squares within 10 meters, because otherwise someone at the edge of the picture would own half of an empty pitch. Teammates don't take space from each other: the question is whether an opponent would get there first.

## Marking is the opponent a defender stays close to over time

For each defender and opponent we measure how far the defender is from a spot 1 meter from the opponent, towards the defender's goal. Picking the nearest opponent in each frame would change every time someone runs past. So the choice is made over the whole clip: changing to another opponent has a price, and it only pays off if the new one stays closer for a while. "Marks nobody" is one of the choices, for a defender who is more than 6 meters from every spot. The best choice is found with dynamic programming, the same idea as the ball's path.

Each defender chooses separately, so two can mark the same opponent, and an opponent can be free. That is what we want to see. The cost is that 6 meters is our definition of "close enough", not a fact: with 5 or 7 the share of time spent marking changes.

Only the team without the ball marks. The ball belongs to the player nearest to it in the picture, not on the map, because the map is wrong when the ball is in the air. With the map, a header by a white player was given to the blue team.

## Ids are repaired with shirt color, place and time

Marking has to follow a player through the whole clip, but the tracker makes mistakes when players hide each other. A new id is joined to an old one if it appears within a second, in the same team, at a place the player could have reached. If the shirt of an id changes to the other team's color for a second or more, the id is cut there, and the same rule joins each piece to the right player.

A model that recognizes people by their looks (re-identification) is the usual way, but it needs another model, and teammates look almost the same at this size. The cost of our way is that a swap between two players of the same team is not noticed.

## Body direction is not measured from a pose model, for now

A pose model finds the joints of a body. RTMPose (the largest Halpe26 version, which also finds heels and toes) was tried on players in the sample clip, who are typically 41 pixels tall. To check it, its answer was compared with the running direction of people running at 4 meters per second or more, because someone that fast almost always faces where they run. A random guess is within 45 degrees in 25% of cases.

| Within 45 degrees of the run | Frames 12-144, one frame | Frames 300-740, one frame | Frames 300-740, five frames |
| --- | --- | --- | --- |
| Feet | 64% | 20% | 22% |
| Hips | 49% | 56% | 57% |
| Shoulders | 61% | 58% | 63% |

The feet only looked good in the first part because almost everyone there ran towards the camera. The model draws most feet pointing down the picture, whatever the player does. The shoulders carry real information, but in about a fifth of the cases the model takes a back for a front. Asking for agreement between the signs didn't filter those mistakes out.

So for now the running direction is the only direction we report, and it says nothing about someone who stands still. This is worth trying again with closer footage, or with a model trained on small football players.

## Speed is the slope of a line through 0.8 seconds of positions

The map sometimes jumps, mostly when a pitch point appears or disappears between frames. Over a short time that looks like a sprint: with 0.4 seconds the sample clip had a "run" of 15.5 meters per second, while the fastest humans reach about 12. With 0.8 seconds the highest was 9.6. A longer time would be steadier, but would blur sharp changes of direction, which matter most here. The cost is that speed is unknown for the first and last 0.2 seconds in which a person is seen.

Giving each pitch point a weight by the model's confidence was also tried, so that points would fade in instead of appearing at once. The biggest jump stayed at 2 meters, so it was left out.

## Pitch points come from a ready-made model, measured on a real-size pitch

roboflow/sports publishes a model that finds 32 known points of the pitch. It runs at 640 pixels wide: on seven frames from across the sample clip it found 8 to 17 points per frame, while at 1280 it found 5 to 10, was three times slower, and in frame 300 it placed points that were outside the picture on its edge, which bent the whole map.

Only the order of the points is taken from that project, not their sizes. Its pitch is 120 by 70 meters with a penalty area 20.15 meters deep, while the laws of the game say 16.5. We use the real sizes, and 105 by 68 meters for the whole pitch. The cost is that in a stadium with another pitch size, distances will be slightly off.

Four points also mean something else than that project says. It places points 11, 12, 19 and 20 in line with the goal area, but the model marks where the arc meets the penalty area, almost 2 meters away. Calculating their position from the other points, over the whole clip, gave 27.0 meters from the far touchline for point 11: the arc is at 26.7, and the goal area at 24.8.

## The map uses every pitch point, and smooths positions instead

The usual way to handle bad points is RANSAC, which looks for a group of points that agree and ignores the rest. On the sample clip it made the map jump more, because the chosen group changes from frame to frame. Using all the points is simpler and steadier. The shaking that is left is reduced by averaging each person's position over 0.2 seconds before and after. The cost is that one very wrong point would bend the map of that frame. If the points disagree by more than 1.5 meters (median), the frame is reported as unknown.

## The focus is movement without the ball

The owner's main question is how players move when they don't have the ball: where they run, which way they face, and whom they mark. So movement, body direction and marking come before passing lanes. Body direction will not rely on the face, which is only a few pixels wide and often turned away from the camera.

## On Windows, PyTorch comes from the CUDA 12.6 index

PyTorch is the library that runs the models, and CUDA is what lets it use an NVIDIA graphics card (GPU). The PyTorch that PyPI has for Windows can't use a GPU at all. The development laptop has a GTX 1050 Ti, from a generation called Pascal, and the CUDA 12.6 builds are the last ones that [still support it](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432).

The cost is a much larger download on Windows, and staying on PyTorch 2.14 there, because later versions no longer have a CUDA 12.6 build. Linux, macOS and Colab are not affected. A computer without an NVIDIA card can use the same build, on the CPU. `.python-version` keeps everyone on Python 3.12, because these builds don't exist for Python 3.15.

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
