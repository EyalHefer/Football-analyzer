# Plan

A web app that takes a clip of one move or attack and answers, frame by frame: who can receive a pass, who is each defender blocking, and where is the open space. The results appear on the video and on a top-down map of the pitch.

The analysis is about a single move, not a whole match, so possession, distance and speed statistics are out of scope.

## Milestones

1. **Setup and first run.** Repository, tests, CI, and a clip with a box and an id on every player. *Done.*
2. **Basic pipeline.** Ball detection good enough to use, team assignment, JSON output per frame. *In review.*
3. **Mini-map.** Detect pitch landmarks and convert pixels to pitch coordinates (homography).
4. **Space.** Nearest-player regions (Voronoi) first, then a pitch control model that accounts for movement.
5. **Passing lanes.** For each teammate of the ball carrier: is the lane open, or can a defender cut it? For each defender: which lanes do they block?
6. **Server.** FastAPI and a background job queue, in Docker.
7. **Web UI.** Pause, step through frames, toggle layers, click a player to see their options. Playwright tests.
8. **Benchmark.** Measure against SoccerNet Game State Reconstruction and publish the numbers.

## Known limit

A broadcast camera shows only part of the pitch. Space analysis is valid only for the visible area, and the map should mark the rest as unknown instead of guessing.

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
