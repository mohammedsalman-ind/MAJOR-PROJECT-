---
title: Weather Whiplash
emoji: 🌧️
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: other
short_description: Reads F1 track wetness from broadcast video and calls the tyre
---

# Weather Whiplash

**Reads an F1 track surface from broadcast video and tells you when to change tyres.**

Pick a race below and hit Analyse. Every frame is scored from 0 (bone dry) to 1
(standing water); the direction that score moves is what the tyre call is made
on. Or drop in your own clip.

## Why it is not plain image classification

> **Drying is a direction, not a look.** A photo of a damp track and a photo of a
> drying track are the same picture. You only know it is drying by comparing
> against a minute ago.

So the image model never learns "drying". It learns one number, **W**, and the
direction comes from watching that number move.

## Nobody hand-labelled anything

There is no manually annotated dataset here. The field's **tyre choice is already
a continuous wetness estimate** — roughly twenty race engineers judging the same
surface every lap, and betting a race on being right:

```
W = (1.0 × n_wet + 0.5 × n_inter + 0.0 × n_slick) / n_running
```

Straight out of [FastF1](https://github.com/theOehrly/Fast-F1). 41 races, 5,657
labelled frames, zero human annotation.

## How good is it

Race-grouped cross-validation, every frame scored out-of-fold on races the model
never saw: **MAE 0.168** against 0.219 for always guessing dry.

**It is effectively blind to heavy rain** — MAE 0.539 on `wet` frames, where it
predicts 0.43 against a true 0.97. Only four races in the training set ran full
wets. The app reports this on screen rather than hiding it.

## What is not in this Space

The extracted stills are F1 broadcast frames and are **not redistributed**. This
deployment ships the DINOv2 embeddings and the tyre-derived labels instead, which
is everything needed to reproduce every number you see — the frame-replay panel
is the only thing that loses its pictures.

Model: [`facebook/dinov2-base`](https://huggingface.co/facebook/dinov2-base),
frozen, with a ridge head.

Broadcast footage © Formula One Management, used for non-commercial research.
Not affiliated with or endorsed by Formula 1, the FIA, or any team.
