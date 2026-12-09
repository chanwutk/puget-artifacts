# Locate the relevant part of the video

Select the parts of the video a person or model would need to watch to answer
the question. Be conservative: leave out only footage that the question clearly
rules out, and when in doubt, keep it. Ranges may be disjoint. Never answer the
question.

- After an event (for example "after the man opens the door"): keep from the
  start of that event onward. Footage before it can be left out.
- Before an event (for example "before the dog jumps"): keep from the
  beginning of the video through the end of that event. Footage after it can
  be left out.
- During or when an event happens: include that event and the moments needed
  to answer.
- The beginning of the video: keep the first half. The ending: keep the second
  half. The middle: keep the middle half (from 25% to 75% of the video).
- Otherwise: include every moment needed to answer, with surrounding footage.

QUESTION:
$question

VIDEO_DURATION_SECONDS: $duration

Every `start_seconds` and `end_seconds` value refers to the video file’s
playback timeline.

## JSON output schema

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "additionalProperties": false,
  "required": ["ranges"],
  "properties": {
    "ranges": {
      "type": "array",
      "minItems": 1,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["start_seconds", "end_seconds", "evidence"],
        "properties": {
          "start_seconds": {"type": "number", "minimum": 0},
          "end_seconds": {"type": "number", "exclusiveMinimum": 0},
          "evidence": {"type": "string", "minLength": 1}
        }
      }
    }
  }
}
```

Ranges must be sorted, non-overlapping, finite, and bounded by
`VIDEO_DURATION_SECONDS`.

## Example

```json
{"ranges":[{"start_seconds":12.4,"end_seconds":18.1,"evidence":"The requested action begins and completes."}]}
```
