# Plan

A web app that takes a clip of one move or attack and shows how the players move without the ball: where each player is, where they are running, which way their body faces, who is marking whom, and which space each run opens. The results appear on the video and on a top-down map of the pitch.

The main thing to show is a chain of events, painted on the grass: a defender leaves their place to go to an opponent, space opens behind them, and another opponent runs into it.

The analysis is about a single move, not a whole match, so possession, distance and speed statistics are out of scope. Speed and direction are used to understand a run, not to rank players.

## Milestones

1. **Setup and first run.** Repository, tests, CI, and a clip with a box and an id on every player. *Done.*
2. **Basic pipeline.** Ball detection good enough to use, team assignment, JSON output per frame. *Done.*
3. **Mini-map.** Detect pitch landmarks and convert pixels to pitch coordinates (homography). *Done.*
4. **Movement.** The speed and running direction of each player, in meters, smoothed over time. *Done.*
5. **Body direction.** Which way each player faces, from the feet, hips and shoulders over several frames. Starts as a small experiment on near and far players, and is marked as unknown when the signs are unclear. *Tried and postponed: not reliable at this picture size, see `docs/decisions.md`.*
6. **Marking.** Who each defender is marking: the opponent they stay close to, move with, and stand between and the goal. Includes when a marker changes. *Done.*
7. **Space.** Nearest-player regions (Voronoi) first, then a pitch control model that accounts for movement. For each run: did it reach open space, pull a defender away, or open space for a teammate? *The map of space is done, and so is the space that opens behind a defender who leaves. Runs that pull a defender away are next.*
8. **Passing lanes.** For each teammate of the ball carrier: is the lane open, or can a defender cut it?
9. **Server.** FastAPI and a background job queue, in Docker.
10. **Web UI.** Pause, step through frames, toggle layers, click a player to see their options. Playwright tests.
11. **Benchmark.** Measure against SoccerNet Game State Reconstruction and publish the numbers.

## Known limit

A broadcast camera shows only part of the pitch. Space analysis is valid only for the visible area, and the map should mark the rest as unknown instead of guessing.

The video shows what a player did, not why. The analysis can say what a run achieved, but not what the player was thinking.

## Findings from the first run

Measured on the first 150 frames (6 seconds) of the sample clip:

- Players are found and followed well: 23.8 people per frame, and 32 ids in total for about 24 people.
- The ball is the weak spot. It was marked in 43 of 150 frames, and some of those marks are the penalty spot, which looks like a ball to the model. Milestone 2 has to solve this, because passing lanes start from whoever has the ball.
- The goalkeeper is sometimes labeled as a player, so the role should come from several frames, not one.

## Findings from milestone 2

Measured on two 150-frame parts of the sample clip. The settings were chosen while looking at the first part only.

| | Frames 0-149 | Frames 450-599 |
| --- | --- | --- |
| Ball detected | 138 | 148 |
| Ball filled in between detections | 12 | 2 |
| Ball missing | 0 | 0 |

- Every third frame was checked by eye (100 frames in total), and the mark was on the ball or, in filled-in frames, on its path. The penalty spot is no longer marked.
- All outfield players who stayed in view were put in the right team, and so were both goalkeepers.
- All of this is one clip from one match, with an unusually clear picture. Other matches still have to be tried.
- People beside the pitch, such as the fourth official and substitutes, are sometimes reported as referees or players. Milestone 3 can remove them, once it is known where the pitch ends.
- An id can still change when a player is hidden for a moment.

## Findings from milestone 3

Measured on all 750 frames of the sample clip, unless it says otherwise:

- Every frame had at least 8 pitch points, so the map never has to be left empty.
- The points agree with each other to about 0.3 meters (median), and the worst point in a frame is off by 0.6 meters on average. This shows how well the points fit together, not the true error of a player's position, which was not measured.
- In a few frames the map still jumps, by up to 2 meters before smoothing. Milestone 4 has to deal with this, because a jump looks like a very fast run.
- Players far from the camera are less exact: one pixel there is a much larger distance.
- All of this is one clip. A clip that shows fewer lines, such as a close-up, still has to be tried.

## Findings from milestone 4

Measured on the first 150 frames of the sample clip:

- An arrow shows where a runner will be in one second. Compared with where they really were a second later, it was off by 0.8 meters (median), while assuming they stand still was off by 3.5. The direction was within 45 degrees in 98% of cases. Both sides of this comparison use the same map, so it doesn't show errors of the map itself.
- In the first 10 frames or so the map itself moves, and all the far players seem to run towards the camera at up to 9 meters per second. These speeds are too high.

## Findings from milestone 6

Measured on all 750 frames of the sample clip. The method was built while looking at this clip, so other clips still have to be tried:

- After repairing the ids, there are exactly 10 outfield players in each team, and each of them keeps one id for the whole clip. The tracker had given three players a new id, and swapped two opponents (8 and 22) who hid each other around frame 280. A few false detections that last a frame or so are left.
- Defenders mark someone in 52% of the time, typically from 4 meters away. The rest of the time they are more than about 6 meters from everyone, for example when they guard an area.
- There is no correct answer to compare with. Two indirect checks were made. A defender's movement, after removing the average movement of their team, follows the marked opponent (correlation 0.31) more than the nearest other opponent (0.16). And changing each setting up and down changed whether someone counts as marking in up to 14% of cases, but almost never whom they mark.
- The team with the ball was checked by eye in close-ups around the changes, and matched them. During a long pass it is still the team that kicked it.
- Marking says who a defender stayed close to. It can't tell whether that was their task.

## Findings from milestone 7, so far

Measured on the sample clip:

- To check the map of space, we asked which team will be nearest to each square one second later. Counting only squares within 8 meters of a player, the map was right in 93% (first half of the clip) and 96% (second half). Using only the current positions, without movement, gave 83% and 90%.
- An attacker who is marked typically has 100 square meters of space, and one who is free has 200. This is expected, because both are based on the distance to opponents, but it shows that they agree.
- The space of a player usually changes by 1 square meter between frames, and by up to 5 in 95% of cases. There are rare jumps of up to 140, which were not looked into.
- Players outside the picture are not known. When a goalkeeper isn't seen, the space near them may look more open than it is.
- The space behind a defender who leaves was found three times in the 30 seconds. All three were looked at in still frames or as numbers, not compared with what a coach would say.
  - 19 goes to 7 (frames 198-251): up to 87 square meters open, and 2 runs towards them the whole time. 2 is in that space about two seconds later, but by then their team had lost the ball for a while.
  - 15 goes to 1 (frames 152-164), and 9 runs towards the space.
  - 8 goes to 13 (frames 63-83), and 22 runs towards the space for part of the time.
  - Only the first case was found with every setting we tried. With stricter settings the other two disappear, and with a minimum of 25 square meters instead of 40 there are eight cases.
