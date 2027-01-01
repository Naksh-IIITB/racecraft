# Method

## The question

After a given lap, how likely is each car to finish in each place? For *N* running cars the answer is an *N* by *N* table of probabilities. Each row (a car) and each column (a place) adds up to one.

## 1. Inputs

`forecast/features.py` describes each car using only laps completed so far:

- **Position:** gaps to the leader, to the cars around it and to the third car away on each side.
- **Pace:** each clean lap is compared with the field's median on the same lap. That removes fuel load, track evolution and weather.
- **Tyres and stops:** compound, age, stops made, and whether a second compound is still owed. "Virtual position" adds the time of any owed stop.
- **Race state:** caution periods, rain and the share of cars on wet tyres.
- **Form:** a running average of finishing places for the driver and team, from earlier races only.
- **Track:** how much places usually change there and how long a stop takes, from earlier races only.
- **Simulation:** the average, spread and range of the simulator's forecast.

## 2. Simulator

`simulation/calibrated.py` runs every car to the flag many times. Each run draws its own pace error, stop timing, safety cars and retirements. Cars that owe a second compound must stop, a safety car closes the field up, and stops are cheaper under caution.

## 3. Learned model

Finishing places have an order, so the model does not treat them as unrelated classes. For each car and each place *k* it estimates

> P(finish in place *k* or better)

with one gradient-boosted classifier that takes *k* as an input. The chance may only rise with *k*, which guarantees a valid distribution. The chance of place *k* is the difference between neighbouring values.

Recent seasons count more: each one weighs 20% less than the one after it.

## 4. Consistency

Separate forecasts can promise first place to two cars. Scaling rows and columns in turn until both add up to one (Sinkhorn balancing) fixes this. In development it also cut the average error from 1.40 to 1.36 places.

## 5. Pit stop comparison

`forecast/what_if.py` forces one car's next stop and simulates the whole field again. Every option shares the same random events, so the difference between two options comes from the stop.

These comparisons show what follows from the simulator's assumptions. They are not evidence about what would really have happened.
