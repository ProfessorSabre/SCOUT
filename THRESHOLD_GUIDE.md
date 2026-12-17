# Drawing Entry and Exit Thresholds: Best Practices

*SPACE Lab, Purdue University Department of Horticulture and Landscape Architecture. December 2026.*

*The threshold map editor and edge processing described here are in development and will be added to this repository once they have been validated. The guide is shared now to support camera planning and site review.*

Entry and exit thresholds tell SCOUT where people can arrive at and leave a site. A person receives an ID when they cross an entry threshold and keeps that ID until they leave through an exit. Anyone who appears in the middle of the site is therefore treated as someone already present who was temporarily lost from view (behind a tree, a wall, or another person) and not as a new visitor. Accurate paths, dwell times, and visitor counts all depend on these thresholds being placed well.

Thresholds are drawn once per site on the camera views map, after the cameras have been calibrated and a sample of footage has been processed. They should be drawn for every site, including those with a single camera or with cameras that fully overlap.

## Quick reference

| Situation | What to draw |
|---|---|
| People walk in or out through the side of a camera's view | A line, 1 to 2 m (3 to 6 ft) **inside** the edge of the view |
| People approach from far away (down a street, across a lawn or parking lot) | An area, from the far limit of People Seen to just inside the dashed 60 px line |
| A camera's picture ends partway along a path, short of the street or building it leads to | An area, from that street or building to 2 m (6 ft) inside the edge of the picture |
| Building door, gate, or stair | A line across the full opening, on the ground in front of it |
| Bus stop, parking bay, or drop-off zone | An area covering only where people get in and out |
| Two camera views meet inside the site | Nothing |
| A location that no camera can see | Nothing, as it will never record anyone |

## Start with the map

The camera views map shows several layers for each camera, and each answers a different question.

- **View** is the ground that the camera frame covers. It does not account for trees, walls, or parked vehicles.
- **People Seen** is where the camera actually detected people. This is the most important layer for placing thresholds. Where View and People Seen disagree, trust People Seen, unless the sample was too short for anyone to have walked there.
- **60 px (dashed)** marks where a person is large enough to be recognized by appearance.
- **Track starts** show where the system first picked people up. Clusters of red points are the best evidence of where people truly arrive.

## Where to place a line relative to the camera view

**Draw lines slightly inside the edge of the camera view.** A line 1 to 2 m inside the edge, with the default 3 m band, performed best in our test footage.

![Threshold placement relative to the camera view](guide_figures/threshold_placement.png)

| Line position (3 m band) | Arrivals recorded | Departures recorded |
|---|---|---|
| 2 m outside the view | 0% | 0% |
| On the edge | 94% | 98% |
| **1 m inside** | **100%** | **100%** |
| **2 m inside** | **100%** | **100%** |
| 3 to 5 m inside | 100% | 100%, but more ground is lost |

*Based on 225 arrivals and 222 departures through the sides of five camera views at two Purdue sites.*

- **Outside the view:** SCOUT can only record what a camera sees. A line outside of the view never records anyone, and everyone who walks in there is left unregistered.
- **On the edge:** This works, but half of the band is wasted and there is no allowance for calibration error. A person is usually detected only after most of their body has entered the frame.
- **Slightly inside:** The band covers the ground where people are first and last detected.
- **Too far inside:** Crossings are still recorded, but the ground beyond the line is lost to the study, as people outside of the thresholds do not receive an ID.

These percentages describe line position alone and assume an accurate map. If a camera's calibration is off by more than about 1 m near a threshold, recalibrate first. Where that isn't possible, widen the band to 4 m.

## When to use a line and when to use an area

**Use a line where people cross at a predictable place,** such as a path, sidewalk, door, gate, or the side of a camera view.

- Extend the line across the full width of the opening, plus the lawn or planting bed on either side if people can walk around the end.
- Keep the 3 m band in most cases. Use 4 m where people are small in the view (under about 40 px), as their mapped positions are less steady there.

**Use an area where people appear gradually.** At the far end of a camera's view there is no single point where detection begins. In our 1080p test footage, half of the people walking toward a camera were first detected at about 50 px tall, but some weren't picked up until they were more than 70 px tall. Someone first detected past a line has already missed it. An area captures that entire stretch of ground.

**Keep areas as small as the situation allows.** Inside an entry and exit area, a person who is briefly lost from view is recorded as leaving, and may then be recorded as a new arrival. Do not include benches, tables, queues, or other places where people linger. An area should cover where people arrive, not where they spend time.

## Build a complete boundary

SCOUT joins the thresholds end to end with straight segments to form the boundary of the site. This has several practical consequences:

- **Draw at least three thresholds.** Fewer than three can't enclose a site. Arrivals and departures are then only recorded for people whose tracks begin or end within a threshold.
- **Place the ends of neighboring lines close together.** Any gap is closed with a straight segment, which can cut across a used space and exclude the people beyond it.
- **Leave gaps only where people can't pass,** such as along a building face, wall, or dense hedge. Where a solid edge bends, carry a line around the corner so the straight segment doesn't cut through the site.
- **Draw areas at their true extent.** An entire area counts as part of the site, and lines and areas may touch, overlap, or cross each other.
- **Cover every way in and out.** Include informal routes such as desire lines across a lawn and gaps in a hedge. A missing entry leaves real arrivals unregistered. A missing exit leaves people "inside" after they have gone, and later arrivals can be given their IDs.

## Overlapping cameras

Thresholds belong to the site and not to any one camera. Draw each entrance once, even when several cameras can see it.

Do not draw a threshold where one camera's view meets another's within the site. People are handed from one camera to the next automatically, and a threshold there would record them as leaving and arriving. If there is a blind gap between cameras, treat it as a threshold only if people can truly enter or leave the site through it.

Where there is a choice, place the threshold where at least one camera sees people at 60 px or taller. A person registered there can be recognized again after a long absence. A smaller person can only be followed by position and timing.

## Direction and names

- **Use two-way thresholds by default.** Nearly every opening in the outdoor built environment is both an entry and an exit. Reserve entry-only and exit-only for places with enforced one-way movement.
- **Name each threshold for the place it leads to or from** (for example, "Library North Door" or "State St West"). These names appear in the output data and in any maps or charts made from it.

## Check your work

Process the sample footage again with the thresholds in place and reopen the map.

| What you see | Likely cause | What to change |
|---|---|---|
| A cluster of unregistered starts near a line | People are first detected past the line | Move the line inward or replace it with an area |
| Unregistered starts along an undrawn edge | A missing entry | Add a threshold |
| Unregistered starts in the middle of the site | People lost behind trees, walls, or other people | Not a threshold problem; consider camera placement |
| A threshold with no arrivals or departures | Outside the view, blocked, or unused | Compare with the footage, then move or remove it |
| One person "present" for an implausibly long time | A missing exit | Add or widen the exit |

### Example: moving a threshold to where people are first seen

Our Purdue Memorial Union test shows the most common correction. The State Street West threshold was drawn at the street corner, where people truly enter the site. The camera's picture ends about 9 m (30 ft) short of it, so people walking in were already past the threshold when they were first detected. It caught 8% of the arrivals on the main walk.

![State Street West before and after it was carried into the camera's view](guide_figures/threshold_moved_to_view_edge.png)

The same steps apply to any threshold that misses people:

1. **Find the cluster.** On the map, look for red track starts on a path that leads to the threshold. Here, 37 people walking in were first seen by this camera, nearly all within 3 m (10 ft) of each other.
2. **Find out why they start there.** If the points line up along the edge of a camera's View, the picture ends there. If they are scattered along the path, something is blocking the view or the people are too small to detect.
3. **Follow the edge of the view, not the street or building.** The edge of a camera's view usually crosses the ground at an angle. Draw the inner side of the area parallel to it.
4. **Carry the inner side 2 m (6 ft) past that edge.** See the table below.
5. **Keep the outer side where it was.** The area then covers all of the ground between the true entrance and the place where people appear.
6. **Process the footage again** and confirm that the red cluster is gone.

| Inner side of the area | Arrivals caught | Departures caught |
|---|---|---|
| As drawn, at the street corner | 8% | 7% |
| On the edge of the view | 18% | 19% |
| 1 m inside | 71% | 64% |
| **2 m inside** | **79%** | **75%** |
| 4 m inside | 84% | 80% |
| 8 m inside | 95% | 86% |

*Based on 73 arrivals and 88 departures along the main walk.*

Going deeper than 2 m adds little and gives up usable ground. At 8 m, people who were only briefly lost from view began to be recorded as arriving or leaving. The people still missed at 2 m were mostly picked up for the first time farther along the walk by the second camera, which is not a threshold problem.

With this single change, the site's unregistered positions fell from 50% to 34%.

Review thresholds whenever a camera is moved, a path or door changes, or vegetation grows in or drops its leaves, as each of these changes where people are first seen.
