# Skillytics Activity Tracker — Drill Taxonomy

## Purpose

This document defines the drill categories, drill data model, player attributes, and sample drills for the Skillytics Activity Tracker.

## Drill Categories

### 1. Agility

Focus:
- Quick feet
- Change of direction
- Acceleration
- Deceleration
- Balance while moving

Attributes improved:
- Agility
- Pace
- Reaction

### 2. Endurance

Focus:
- Match fitness
- Repeated sprint ability
- Work rate
- Recovery between efforts

Attributes improved:
- Stamina
- Pace
- Strength

### 3. Strength

Focus:
- Lower-body strength
- Core strength
- Balance
- Explosiveness
- Injury resistance

Attributes improved:
- Strength
- Pace
- Agility

### 4. Ball Mastery

Focus:
- Touches
- Weak foot
- Close control
- First touch
- Dribbling rhythm

Attributes improved:
- Ball Control
- Weak Foot
- Agility

### 5. Reaction

Focus:
- Scan/react/move
- Directional response
- Decision-making sharpness
- Football-specific reaction

Attributes improved:
- Reaction
- Agility
- Ball Control

## Player Attributes

### Pace
Sprint speed, acceleration, and short-burst movement.

### Stamina
Ability to sustain effort and recover between high-intensity actions.

### Agility
Change of direction, foot sharpness, balance, and body control.

### Strength
Core strength, lower-body strength, balance, and physical resilience.

### Ball Control
Touch quality, close control, and comfort manipulating the ball.

### Weak Foot
Confidence and control using the non-dominant foot.

### Reaction
Ability to respond quickly to cues, movement, and changing situations.

## Drill Data Model

Each drill should include:
- id
- name
- category
- durationSeconds
- difficulty
- equipment
- description
- instructions
- xpReward
- attributes improved

Categories:
- agility
- endurance
- strength
- ball_mastery
- reaction

Difficulty:
- beginner
- intermediate
- advanced

## Sample Drills

### Agility Drill 1: Cone Chaos

Category: Agility  
Duration: 60 seconds  
Equipment: 4 cones  
XP: 30

Description:
A fast reaction and change-of-direction drill using four cones.

Instructions:
1. Set up four cones in a square.
2. Start in the middle.
3. Move quickly to each cone based on the cue.
4. Return to the middle after each movement.
5. Stay light on your feet.

Attributes:
- Agility +3
- Reaction +2
- Pace +1

### Agility Drill 2: Defender Escape

Category: Agility  
Duration: 90 seconds  
Equipment: Ball, 2 cones  
XP: 35

Description:
A football-specific escape drill for beating a defender with a quick first step.

Instructions:
1. Start with the ball between two cones.
2. Take quick touches forward.
3. Perform a sharp change of direction.
4. Accelerate away for 3–5 meters.
5. Reset and repeat.

Attributes:
- Agility +3
- Ball Control +2
- Pace +2

### Agility Drill 3: Quick Feet Burst

Category: Agility  
Duration: 45 seconds  
Equipment: None  
XP: 25

Description:
A no-equipment quick-feet drill to improve rhythm and sharpness.

Instructions:
1. Stand in an athletic stance.
2. Move feet quickly in place.
3. Every 10 seconds, add a 2-meter burst.
4. Reset and repeat.

Attributes:
- Agility +2
- Pace +2
- Reaction +1

### Endurance Drill 1: 90-Second Press

Category: Endurance  
Duration: 90 seconds  
Equipment: None  
XP: 35

Description:
A high-intensity conditioning drill that simulates pressing during a match.

Instructions:
1. Jog in place for 15 seconds.
2. Sprint forward for 5 meters.
3. Shuffle back.
4. Repeat continuously for 90 seconds.
5. Maintain intensity until the end.

Attributes:
- Stamina +3
- Pace +2
- Strength +1

### Endurance Drill 2: Match Engine

Category: Endurance  
Duration: 180 seconds  
Equipment: Ball optional  
XP: 50

Description:
A football-specific conditioning drill using jog, sprint, shuffle, and recovery movements.

Instructions:
1. Jog for 20 seconds.
2. Sprint for 10 seconds.
3. Shuffle side-to-side for 20 seconds.
4. Rest for 10 seconds.
5. Repeat for 3 minutes.

Attributes:
- Stamina +4
- Pace +2
- Agility +1

### Endurance Drill 3: Last 5 Minutes

Category: Endurance  
Duration: 120 seconds  
Equipment: None  
XP: 40

Description:
A fatigue-resistance drill designed to simulate the final minutes of a match.

Instructions:
1. Perform 20 seconds of fast feet.
2. Sprint for 5 meters.
3. Backpedal to start.
4. Rest for 10 seconds.
5. Repeat until time ends.

Attributes:
- Stamina +3
- Reaction +1
- Strength +1

### Strength Drill 1: Explosive Legs

Category: Strength  
Duration: 120 seconds  
Equipment: None  
XP: 40

Description:
Lower-body strength and explosiveness drill for footballers.

Instructions:
1. Perform 10 jump squats.
2. Perform 10 reverse lunges.
3. Perform 10 calf raises.
4. Rest for 20 seconds.
5. Repeat.

Attributes:
- Strength +4
- Pace +1
- Stamina +1

### Strength Drill 2: Shield The Ball Core

Category: Strength  
Duration: 90 seconds  
Equipment: None  
XP: 35

Description:
Core stability drill to improve balance and strength under pressure.

Instructions:
1. Hold plank for 30 seconds.
2. Hold side plank for 20 seconds each side.
3. Rest for 20 seconds.
4. Repeat if possible.

Attributes:
- Strength +3
- Agility +1
- Ball Control +1

### Strength Drill 3: Balance Warrior

Category: Strength  
Duration: 90 seconds  
Equipment: Ball optional  
XP: 30

Description:
Single-leg balance drill for stability and injury resistance.

Instructions:
1. Stand on one leg for 30 seconds.
2. Switch legs.
3. Add small ball touches if comfortable.
4. Keep body controlled.

Attributes:
- Strength +2
- Agility +2
- Ball Control +1

### Ball Mastery Drill 1: 1000 Touch Club

Category: Ball Mastery  
Duration: 180 seconds  
Equipment: Ball  
XP: 45

Description:
A ball mastery drill focused on repeated touches and rhythm.

Instructions:
1. Use inside touches for 30 seconds.
2. Use sole rolls for 30 seconds.
3. Use outside touches for 30 seconds.
4. Repeat.
5. Keep the ball close.

Attributes:
- Ball Control +4
- Weak Foot +1
- Agility +1

### Ball Mastery Drill 2: Weak Foot Tax

Category: Ball Mastery  
Duration: 120 seconds  
Equipment: Ball  
XP: 40

Description:
A weak-foot confidence drill.

Instructions:
1. Use only your weak foot.
2. Perform inside touches.
3. Perform sole rolls.
4. Perform short passes against a wall if available.
5. Keep control clean.

Attributes:
- Weak Foot +4
- Ball Control +2

### Reaction Drill 1: Scan And React

Category: Reaction  
Duration: 90 seconds  
Equipment: Ball optional  
XP: 35

Description:
A reaction drill where the player responds quickly to movement cues.

Instructions:
1. Start in a ready stance.
2. React to random cues.
3. Move left, right, forward, or backward.
4. Add ball touches if comfortable.
5. Stay sharp and balanced.

Attributes:
- Reaction +4
- Agility +2
- Ball Control +1
