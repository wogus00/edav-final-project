# What happens when a soccer player receives the ball under pressure?

Imagine a player receiving a pass as a defender closes in. Can she pass the ball on? If she completes the pass, does her teammate have room to play?

## Data and method

SkillCorner supplied the 2025 National Women’s Soccer League (NWSL) event data for the CSAS challenge, edition 1093. The analysis uses the 160 matches with a `player_possessions.csv` file, including regular-season and playoff games. Each observation starts when a player receives a pass and ends when her individual possession ends.

Of 87,155 pass receptions (`start_type == "pass_reception"`), 2,691 lacked a pressure rating and another 36 had an unknown ending. Removing those left **84,428 receptions**. SkillCorner’s `overall_pressure_start` field gives five pressure levels at the moment of reception. A recorded “no pressure” is a valid observation. A blank rating tells us nothing about pressure.

## Pressure Relief Rate (PRR)

I designed this measure to answer one question. When a player receives the ball under **high or very high pressure** and completes a pass, how often does her teammate receive it under **low or no pressure**?

**PRR = 100 × passes that relieve pressure ÷ eligible completed passes.** Each player needs a pressure rating at the moment she receives the ball. A pass from high to low pressure counts as relief. A pass from high to medium stays in the denominator and adds nothing to the numerator.

To identify the receiver, I looked at the very next possession in the same match and period, before filtering out any events. It had to be a pass reception by the intended teammate. Of 8,411 completed passes after a high or very high pressure reception, 771 lacked a match and 145 more lacked a receiver rating. That left 7,495 eligible passes. Of those, 2,131 relieved pressure, giving **2,131 ÷ 7,495 = 28.4%**.

## 1. Pressure was most common in front of the opponent’s goal

The map uses SkillCorner’s three field thirds (`third_start`) and five lanes (`channel_start`). Each team attacks toward the right. In each of the 15 zones, divide receptions under high or very high pressure by all receptions in that zone. Darker zones indicate a higher share. The field markings show the layout of a typical pitch.

Along the center lane, the share rose from 5% in the defensive third (411 of 8,968) to 10% in midfield (882 of 8,874) and 52% in the attacking third (1,686 of 3,256).

![Pitch heatmap of pressure at reception. The center of the attacking third had the highest rate, at 52%.](figures/pressure-map.png)

The continuous heatmap uses the same 84,428 receptions and the same definition of high or very high pressure. At each point on a one-meter grid, I counted receptions within eight meters and calculated the share under high or very high pressure. I chose that radius to keep at least 50 receptions per location, including near the corners. The counts range from 57 to 3,844. The circles overlap, so adding the rows would double-count receptions.

SkillCorner’s `x_start` and `y_start` coordinates already orient play toward the right, with midfield at (0, 0). Field sizes vary. I used a reference pitch measuring 105 by 68 meters and included all nearby receptions, even those just beyond its edges. The chart blends colors between adjacent grid points. The two highlighted spots are equally far up the field. In front of goal at (45, 0), 457 of 501 receptions (91%) involved high or very high pressure. Out wide at (45, 25), the figure was 348 of 816 (43%).

![The continuous heatmap highlights a concentration of high or very high pressure directly in front of the opponent’s goal.](figures/pressure-heatmap.png)

## 2. Under very high pressure, most receptions ended without a pass

The largest difference between no pressure and very high pressure was the share of receptions that ended without a pass. It rose from **1% to 57%**. Over the same comparison, the share ending in an incomplete pass rose from 8% to 14%, and the share ending in a completed pass fell from 91% to 29%.

![Completed passes, incomplete passes and no pass attempted as shares of all receptions at five pressure levels.](figures/outcomes-by-pressure.png)

Each bar divides the receptions at a given pressure level into three outcomes. Attempts have `end_type == "pass"`. A successful attempt counts as a completed pass. I grouped unsuccessful and offside attempts as incomplete. The remaining receptions ended in a shot, a foul, a clearance or a loss of possession. Each segment uses all receptions at that pressure level as its denominator. I rounded only the labels.

For example, the 3,008 receptions under very high pressure included 873 completions, 427 incomplete passes and 1,708 without a pass. The 873 completions represent 29% of all receptions and 67% of the 1,300 pass attempts in this group.

## 3. Backward passes relieved pressure most often

I calculated PRR separately for each pass direction. Backward passes relieved pressure 51.0% of the time (1,137 of 2,231), compared with 25.4% for sideways passes (948 of 3,726) and 3.0% for forward passes (46 of 1,538).

![Pressure relief rates were 51.0% backward, 25.4% sideways and 3.0% forward.](figures/pressure-relief.png)

I combined SkillCorner’s left and right passes into one sideways group. A forward pass can advance the ball even if the next player still faces pressure. Field position and passing options can differ across directions, so this comparison cannot tell a coach which pass to choose.

## Field position for further discussion

For each field third (`third_start`), divide the number of receptions with high or very high pressure by all receptions there. The share rose from 11.5% in the defensive third to 17.3% in midfield and 39.1% in the attacking third.

![High or very high pressure at reception in the three thirds of the field.](figures/1-field.png)

## Reproduce the analysis

See the [setup and reproduction instructions](../README.md#reproduce-the-figures) to redraw the charts or rebuild the tables from SkillCorner match files.

| Aggregate table | What each row counts |
| --- | --- |
| [counts.csv](tables/counts.csv) | Receptions, pass attempts and completions for one field third, lane and pressure level |
| [local-pressure.csv](tables/local-pressure.csv) | All receptions and those under high or very high pressure within eight meters of one grid point |
| [relief.csv](tables/relief.csv) | Eligible completions and passes that relieved pressure in one direction |
