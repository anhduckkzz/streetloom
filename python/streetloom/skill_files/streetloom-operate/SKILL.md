---
name: streetloom-operate
description: Operate the Streetloom driving simulator through its tools (MCP, HTTP or Session.call). Use when asked to start a world, drive, look through cameras, place vehicles or people, change lights or weather, or try what happens.
---

# Operate the simulator through tools

Time stands still between calls. It passes only in `drive` and `follow_path`, so think as long as you like. The same seed and the same calls give the same result.

## Order of work

1. `options` once, for names. Do not guess names of maps, scenarios or vehicles.
2. `start` (or `start_task` for a goal with a score). Use `cameras="none"` when you need no pictures; it is faster. Starting again with the same map and size takes moments, another map takes seconds.
3. See before you act: `road` for lanes, turns and lights ahead, `describe` for the nearest others, `look` only when a picture tells more than numbers.
4. Act, then read `events` in the result.

## Pick the right level for driving

| You want | Use |
|---|---|
| The car to get somewhere by itself | `go_to` (a place, a lane, or `turn="left"`), then `drive` with `until=["arrived"]` |
| The built-in driver to behave differently | `set_driver(style="cautious")`, `max_speed`, `ignore_lights` and so on, then `drive` |
| A lane change now | `command(who="ego", action="lane_left")`, then `drive` with `until=["changed_lane"]` |
| Your own path | `follow_path(points=[[10, 0], [20, 1.5]], speed=6)`; points are [ahead, left] from the car now |
| A speed and a steering angle | `drive(speed=5, steering=0.1)` |
| Raw pedals | `drive(throttle=-1)` |

Near other road users use short steps, 0.5 to 1 second. Everywhere else long steps with `until` save calls.

## Units and signs

Metres, ahead of the car and to its left; negative is behind and right. Speeds are m/s: 50 km/h is 13.9. Steering and throttle go from -1 to 1, steering left is positive.

## Save calls

- `batch` runs up to 200 calls at once. Set a whole scene up in one.
- `what_if` tries up to 32 ways to go on without taking any. Ask it before a risky move.
- `remember` before an experiment, `go_back` after it.
- `history(save_as="run")` writes the calls down; `streetloom call --file` repeats them exactly.

## When something goes wrong

Errors say what to change; read them and call again. After a crash the world goes on, but the car is damaged: `go_back` or `start`. People never avoid each other, and others brake for you only if they can.
