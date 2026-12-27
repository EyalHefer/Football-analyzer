# Plan

A web app that takes a clip of one move or attack and answers, frame by frame: who can receive a pass, who is each defender blocking, and where is the open space. The results appear on the video and on a top-down map of the pitch.

The analysis is about a single move, not a whole match, so possession, distance and speed statistics are out of scope.

## Milestones

1. **Setup and first run.** Repository, tests, CI, and a clip with a box and an id on every player. *In progress.*
2. **Basic pipeline.** Ball detection good enough to use, team assignment, JSON output per frame.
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
