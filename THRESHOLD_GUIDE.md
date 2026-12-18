# Drawing Entry and Exit Thresholds

*SPACE Lab, Purdue University Department of Horticulture and Landscape Architecture. December 2026.*

*The threshold editor and edge processing described here are in development and will be added to this repository once they have been validated. The guide is shared now to support camera planning and site review.*

Thresholds tell SCOUT where people come into a site and where they leave it. A person gets an ID when they come in through a threshold and keeps it until they leave through one. Anyone who seems to appear in the middle of the site is treated as someone who was already there and was briefly hidden, behind a tree, a wall, or another person, rather than as a new visitor. Paths, time on site, and visitor counts all depend on the thresholds.

Every site needs thresholds, including sites with one camera.

## The short version

1. **Draw where people really come and go.** Doors, gates, paths, street corners, the edges of lawns and plazas. Draw on the aerial photo by eye. Nothing needs to be measured.
2. **Let SCOUT check them.** After some footage has been processed, the editor compares your thresholds with where the cameras actually first and last saw people, and suggests changes as orange dashed outlines.
3. **Accept or reject each suggestion, then save.** You stay in charge: nothing changes unless you accept it. Accepting keeps your own shape too, shown as a dark outline: maps and reports show yours, and SCOUT uses its larger shape only to tell who came in that way. Thresholds are reviewed once. After you save that review, SCOUT leaves them alone for good, so you never have to keep re-adjusting.

## Line or area?

**A line** is for a narrow way in, where everyone crosses at about the same spot: a door, a gate, a path, a gap in a hedge, a stair. *If you could tie a ribbon across it, use a line.*

**An area** is for a wide way in, where people arrive anywhere along an edge or from several directions at once: a street corner, the edge of a lawn, plaza, or parking lot, a bus stop. *If people spread out as they arrive, use an area.*

When you are unsure, use an area.

## Eight common situations

![How to draw thresholds in eight common situations](guide_figures/threshold_cases.png)

1. **Door or gate.** Draw a line across the whole opening, on the ground just in front of it.
2. **Path or gap in a hedge.** Draw a line from one edge of the path to the other, and a little past both edges, so people who cut the corner are caught.
3. **Open edge.** Where people step off a lawn or out of a parking lot anywhere along its length, draw an area along the whole edge.
4. **Street corner.** Draw an area over the whole corner where people step up from the crossings, not a line across one crossing.
5. **A camera's picture ends before the entrance.** Draw at the real entrance anyway. SCOUT will notice that people are first seen farther in and suggest a shape that reaches them (see *Reading SCOUT's suggestions* below).
6. **Seats near an entrance.** Keep benches, tables, café seating, and lawns where people sit out of areas. Someone sitting inside an area who is briefly hidden can be counted as leaving and coming back as a new person.
7. **Where two cameras' views meet.** Draw nothing there. SCOUT hands people from one camera to the next on its own.
8. **Every way in and out.** The thresholds should close around the site, with gaps only where nobody can pass, such as a building wall or a fence. Include informal routes: worn paths across a lawn, gaps in a hedge. A missed way in leaves real visitors without an entry; a missed way out leaves people "on site" after they have gone.

## A few more rules

- **Draw only where a camera can see.** On the editor's map, *People seen* shows where the cameras actually picked people up. A threshold where nobody was seen will never record anyone, and the editor warns you while you draw it.
- **Draw each entrance once,** even when several cameras can see it. Thresholds belong to the site, not to a camera.
- **Make thresholds two-way** unless people really can only go one way (a one-way turnstile, for example).
- **Name each threshold after the place,** for example "Library North Door" or "State St West". The names appear in the data and in every map and chart made from it.
- **Use the clean imagery.** In Indiana, choose *Indiana orthophotos 2021–2024* in the imagery list. The "most recent" option currently shows colored noise in some places.

## Reading SCOUT's suggestions

![A suggestion in the threshold editor](guide_figures/threshold_suggestion_example.png)

After footage has been processed, open the editor again. Each threshold that is missing people gets a note in the *Suggested adjustments* list and, where SCOUT can fix it, an orange dashed outline on the map.

| The editor says | What it means | What to do |
|---|---|---|
| "No change needed" | The cameras first and last saw people on this threshold. | Nothing. |
| "Cameras first or last saw *N* people just inside it … Suggested shape catches …" | People are being picked up a few steps past your threshold, usually because the camera's picture ends there or something blocks the view. | Click **Show** to look at it. **Accept** if the orange outline covers ground people pass through on their way in or out. **Reject** if it covers a place people use for something else, or reaches farther into the site than a way in really goes. |
| "… Left out a place where *N* people stayed." | SCOUT found seating or a standing spot and kept it out of the suggestion. | Usually accept. |
| "Already reviewed." | You reviewed this threshold before. | Nothing. If it still looks wrong, redraw it by hand. |
| "… most of that ground is where people sit or stand … Check it by hand." | People are missed here, but the ground they appear on is also where people spend time, so SCOUT won't suggest a shape. | Look at the footage. If people are coming in from somewhere you haven't drawn, add a threshold there. If the seating sits right at the entrance, leave the threshold as drawn. |

After accepting suggestions you can still drag any corner. Save the file when you are done, and process the footage again to see the result.

**How long it takes.** These steps run on an ordinary laptop or desktop computer, with no special graphics card, from the processed position data; video is not needed. On our test laptop the editor page, suggestions included, took about 3 seconds to build for 15 minutes of three cameras, and 16 seconds for four hours (using up to 2.6 GB of memory). An older office computer may take two to three times as long. A few hours of typical activity is plenty for the suggestions, so there is no need to load a whole week. Opening the page and drawing are instant; the aerial photo can take 10 to 20 seconds to load the first time.

## Check your work

After saving and processing again, look at where person tracks started on the editor's map:

| What you see | Likely cause | What to do |
|---|---|---|
| Red starts bunched just past a threshold | People are first seen past it. | Accept SCOUT's suggestion, or redraw it farther in. |
| Red starts along an edge with no threshold | A way in that wasn't drawn. | Add a threshold there. |
| Red starts scattered in the middle of the site | People hidden behind trees, walls, or crowds. | Not a threshold problem. Consider camera placement. |
| A threshold with no arrivals or departures | Outside the cameras' views, blocked, or unused. | Check it against *People seen*, then move or remove it. |

Review the thresholds whenever a camera is moved, a path or door changes, or trees leaf out or drop their leaves, since each changes where people are first seen.

---

## Background: how this was tested

*This section is for researchers and reviewers. You don't need it to draw thresholds.*

**Why SCOUT suggests changes instead of asking you to measure.** People are rarely detected right at the edge of a camera's picture: most of a body has to be in view first, and people far from a camera are only picked up once they are large enough. In our test footage the place where people were first seen sat anywhere from on the edge of the picture to about 11 m inside it, depending on the camera, the angle, and what stood in the way. Nobody can judge that on an aerial photo, but the processed footage shows it directly.

**How a suggestion is made** (`threshold_adjust.py`). For every person who walked at least 3 m, SCOUT takes the first and last place they were seen on site. People already on site when the recording started are left out entirely: they say nothing about where people come in. SCOUT treats anyone in view when recording begins, and anyone first seen inside the site in the first 30 seconds, as already there. Someone who comes in through a threshold during those 30 seconds is still an arrival. Last sightings in the recording's final 30 seconds are left out too. Places already inside a threshold count as caught. The others go to the nearest threshold within 12 m; farther away, the person was more likely lost and found mid-site. A missed person also counts only if the cameras could not see the ground just beyond them: the next 4 m ahead of a last sighting, or behind a first one, along the way they were walking. Where at least 10 different people were seen on half of that ground, the person was lost by tracking in plain view (in a group, or crossing someone), not hidden from the cameras, and moving the threshold there would turn those tracking losses into false arrivals. If a threshold missed at least five people, the closest 80% of them are covered with a 1.5 m margin and joined into one shape. Places where three or more people sat or stood still for 30 seconds or more are cut back out. A suggestion that would catch fewer than a quarter of the missed people is not offered, and the threshold is left for a person to check.

**Results on two Purdue test sites** (people registered at a threshold, from identity runs on the same footage):

| | Thresholds as first drawn | Adjusted by hand | Every suggestion accepted |
|---|---|---|---|
| Memorial Union, 3 cameras, 8 minutes: positions belonging to people who never came in through a threshold | 39% | 27% | 22% |
| Founders Square, 3 cameras, 15 minutes: the same | 51% | 27% | 25% |

At the Memorial Union, the share of time six people labelled by eye carried the right ID was the same (59%) in all three versions. The suggestions match or slightly beat our own hand adjustments.

**What a reviewer's rejection taught us.** The first version of the rule suggested moving State Street West at the Memorial Union about 9 m into the plaza, and our reviewer rejected it as reaching too far into the site. Most of the people behind it had not been hidden from the cameras at all: they were walking along the main walk and were lost by the tracker about 7 m short of the threshold, on ground where dozens of other people were seen. Moving a threshold to meet such people would turn tracking losses into false arrivals. The rule now ignores people lost on ground the cameras watch well, leaves out everyone already on site when recording starts, and adjusts each threshold only once. State Street West's suggestion shrank to about 5 m, while the four suggestions the reviewer accepted at Founders Square were unchanged. The Memorial Union figure in the table uses the revised rule.

**Line placement relative to a camera's view** (225 arrivals and 222 departures through the sides of five camera views at two sites, 3 m band): a line just outside the picture recorded nobody; on the edge, 94% of arrivals and 98% of departures; 1 to 2 m inside, all of them. This is why the editor reaches into the picture rather than stopping at its edge.

![Threshold placement relative to the camera view](guide_figures/threshold_placement.png)

**An earlier hand adjustment** (State Street West, Memorial Union). The camera's picture ended about 9 m short of the street corner where the threshold was drawn, so it caught 8% of the arrivals on the main walk. Carrying its inner side 2 m into the picture caught 79%; going farther added little. The automatic suggestion now makes this kind of change.

![State Street West before and after it was carried into the camera's view](guide_figures/threshold_moved_to_view_edge.png)

**Limits.** These figures come from three test sites recorded with volunteers' phones over 8 to 15 minutes each. They are test results, not measurements from permanent installations. The rule's settings (3 m, 12 m, 80%, 1.5 m, 30 seconds, 10 people within 4 m) were chosen on this footage and will be checked again on longer recordings from permanent cameras.
