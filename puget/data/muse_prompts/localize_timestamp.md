# Locate evidence for a question with a supplied timestamp

The question contains one or more supplied timestamp expressions:

$timestamp_anchors_json

A supplied timestamp can mean either:

- `file_timeline`: a position on the video file’s playback timeline; or
- `on_screen_display`: a match clock, scoreboard, timer, countdown, CCTV time,
  subtitle time, or another timestamp visible inside the frames.

Evaluate both interpretations independently. Do not assume that a visible
clock value equals the file playback position. If, for example, match clock
`73:20` appears at file time `342.1` seconds, the output range starts near
`342.1`, never at `4400`.

Every `start_seconds` and `end_seconds` value in every interpretation must use
the video file’s playback timeline. Retain both interpretations. If you are
confident which interpretation the question intends, identify it as
`preferred_mode`; otherwise use `uncertain`. Never answer the question.

In each interpretation, be conservative: leave out only footage that the
question clearly rules out, and when in doubt, keep it. If the question asks
about something after an event or time, keep from that point onward; if it asks
about something before an event or time, keep from the beginning of the video
through that point. If it refers to an event, include the interval in which
that event happens.

QUESTION:
$question

VIDEO_DURATION_SECONDS: $duration

## JSON output schema

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "question_timestamp_text",
    "preferred_mode",
    "preferred_mode_confidence",
    "preferred_mode_reason",
    "interpretations"
  ],
  "properties": {
    "question_timestamp_text": {"type": "array", "items": {"type": "string"}},
    "preferred_mode": {
      "enum": ["file_timeline", "on_screen_display", "uncertain"]
    },
    "preferred_mode_confidence": {"enum": ["high", "medium", "low"]},
    "preferred_mode_reason": {"type": "string", "minLength": 1},
    "interpretations": {
      "type": "array",
      "minItems": 2,
      "maxItems": 2,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["mode", "status", "ranges", "notes"],
        "properties": {
          "mode": {"enum": ["file_timeline", "on_screen_display"]},
          "status": {"enum": ["located", "not_located", "out_of_bounds"]},
          "ranges": {
            "type": "array",
            "items": {
              "type": "object",
              "additionalProperties": false,
              "required": [
                "start_seconds",
                "end_seconds",
                "observed_on_screen_timestamp",
                "evidence"
              ],
              "properties": {
                "start_seconds": {"type": "number", "minimum": 0},
                "end_seconds": {"type": "number", "exclusiveMinimum": 0},
                "observed_on_screen_timestamp": {
                  "type": ["string", "null"]
                },
                "evidence": {"type": "string", "minLength": 1}
              }
            }
          },
          "notes": {"type": "string"}
        }
      }
    }
  }
}
```

The two interpretation entries must have distinct modes. `located` requires
one or more valid ranges; `not_located` and `out_of_bounds` require an empty
range list. A preferred mode other than `uncertain` must be `located`.
`observed_on_screen_timestamp` is required for located on-screen ranges and is
`null` for file-timeline ranges.

## Example: on-screen match clock is preferred

```json
{
  "question_timestamp_text": ["73:20"],
  "preferred_mode": "on_screen_display",
  "preferred_mode_confidence": "high",
  "preferred_mode_reason": "The question names the match clock.",
  "interpretations": [
    {
      "mode": "file_timeline",
      "status": "out_of_bounds",
      "ranges": [],
      "notes": "73:20 exceeds the video file duration."
    },
    {
      "mode": "on_screen_display",
      "status": "located",
      "ranges": [
        {
          "start_seconds": 342.1,
          "end_seconds": 347.8,
          "observed_on_screen_timestamp": "73:20",
          "evidence": "The match clock reaches 73:20 and the requested event occurs."
        }
      ],
      "notes": "The visible scoreboard supplies the requested clock."
    }
  ]
}
```
## Example: file playback time is preferred

```json
{
  "question_timestamp_text": ["45 seconds into the video"],
  "preferred_mode": "file_timeline",
  "preferred_mode_confidence": "high",
  "preferred_mode_reason": "The question explicitly refers to elapsed video time.",
  "interpretations": [
    {
      "mode": "file_timeline",
      "status": "located",
      "ranges": [
        {
          "start_seconds": 43.0,
          "end_seconds": 48.0,
          "observed_on_screen_timestamp": null,
          "evidence": "The requested event surrounds file time 45 seconds."
        }
      ],
      "notes": "The timestamp is a playback position."
    },
    {
      "mode": "on_screen_display",
      "status": "not_located",
      "ranges": [],
      "notes": "No relevant on-screen clock is visible."
    }
  ]
}
```
